//! Fail-closed OS-level process confinement seam (inspired by `ctx.sandbox.confine`).
//!
//! Zero external crates:
//! - **Linux:** Native in-kernel **Landlock LSM** (`landlock_create_ruleset`, `landlock_add_rule`,
//!   `landlock_restrict_self`) applied via `pre_exec` on the child process and irreversibly
//!   inherited by every subprocess/grandchild it spawns. Works on Linux 5.13+ (including WSL2 and
//!   containers) with zero external binaries!
//! - **Fail-closed:** When `SandboxMode::WorkspaceWrite` or `SandboxMode::ReadOnly` is requested
//!   and the host OS cannot enforce confinement, returns `SANDBOX_UNAVAILABLE` instead of silently
//!   executing unconfined!

use anyhow::Result;
#[cfg(not(target_os = "linux"))]
use anyhow::bail;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tokio::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    /// No OS sandbox confinement (default for trusted local workspaces).
    #[default]
    DangerFullAccess,
    /// OS-enforced confinement: read-only filesystem everywhere except `<cwd>`, `/tmp`, `/dev/null`,
    /// and session-private scratch directories.
    WorkspaceWrite,
    /// OS-enforced confinement: read-only everywhere (including `<cwd>`); writes allowed only to
    /// `/tmp` and `/dev/null` for REPL stdout capture & compiler scratch files.
    ReadOnly,
}

impl SandboxMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SandboxMode::DangerFullAccess => "danger-full-access",
            SandboxMode::WorkspaceWrite => "workspace-write",
            SandboxMode::ReadOnly => "read-only",
        }
    }

    pub fn is_confined(&self) -> bool {
        !matches!(self, SandboxMode::DangerFullAccess)
    }
}

impl std::str::FromStr for SandboxMode {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" | "danger-full-access" | "full" => Ok(SandboxMode::DangerFullAccess),
            "workspace-write" | "workspace" | "ws" => Ok(SandboxMode::WorkspaceWrite),
            "read-only" | "ro" => Ok(SandboxMode::ReadOnly),
            other => Err(format!(
                "unknown sandbox mode '{other}' (expected off, workspace-write, read-only)"
            )),
        }
    }
}

/// Guard holding any OS ruleset handle until `Command::spawn()` finishes.
pub struct SandboxGuard {
    #[cfg(target_os = "linux")]
    _ruleset_file: Option<std::fs::File>,
}

/// Human-readable status of OS sandboxing on this host (shown in `seffle doctor`).
pub fn backend_status() -> String {
    #[cfg(target_os = "linux")]
    {
        let abi = linux_landlock::abi_version();
        if abi >= 1 {
            return format!("ok (Linux Landlock ABI v{abi})");
        }
        return "unavailable (Linux kernel lacks Landlock LSM)".to_string();
    }
    #[cfg(not(target_os = "linux"))]
    {
        "unavailable (OS sandbox currently requires Linux Landlock 5.13+)".to_string()
    }
}

/// Create a `0700` session/worker-private scratch directory for confined `TMPDIR` usage.
pub fn make_private_scratch_dir(prefix: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(dir)
}

/// Apply fail-closed OS confinement to a `tokio::process::Command` before spawning.
///
/// The returned `SandboxGuard` MUST be kept alive until `cmd.spawn()` returns so the kernel
/// ruleset descriptor stays open across `fork()`/`pre_exec()`.
///
/// Unlike coarse `/tmp` allowlists, confined processes only get write access to `cwd` (in
/// `WorkspaceWrite`), the private `scratch_dir` (exposed via `TMPDIR`), explicit `extra_writable`
/// paths, and `/dev/null` — keeping the rest of `/tmp` and the host filesystem strictly read-only.
pub fn confine_command(
    cmd: &mut Command,
    cwd: &Path,
    scratch_dir: Option<&Path>,
    extra_writable: &[PathBuf],
    mode: SandboxMode,
) -> Result<SandboxGuard> {
    if !mode.is_confined() {
        return Ok(SandboxGuard {
            #[cfg(target_os = "linux")]
            _ruleset_file: None,
        });
    }

    #[cfg(target_os = "linux")]
    {
        let mut required_writable = Vec::new();
        if mode == SandboxMode::WorkspaceWrite {
            required_writable.push(cwd.to_path_buf());
        }
        if let Some(scratch) = scratch_dir {
            cmd.env("TMPDIR", scratch);
            required_writable.push(scratch.to_path_buf());
        }
        for p in extra_writable {
            required_writable.push(p.clone());
        }
        let optional_writable = vec![
            PathBuf::from("/dev/null"),
            PathBuf::from("/dev/zero"),
            PathBuf::from("/dev/pts"),
        ];
        let ruleset = linux_landlock::build_ruleset(&required_writable, &optional_writable)?;
        use std::os::unix::io::AsRawFd;
        let fd = ruleset.as_raw_fd();
        unsafe {
            cmd.pre_exec(move || linux_landlock::restrict_self_in_child(fd));
        }
        return Ok(SandboxGuard {
            _ruleset_file: Some(ruleset),
        });
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (cmd, cwd, scratch_dir, extra_writable);
        bail!(
            "SANDBOX_UNAVAILABLE: OS-level `--sandbox {}` requires Linux Landlock (5.13+). Run inside Linux/WSL2 or a container, or omit `--sandbox`.",
            mode.as_str()
        );
    }
}

#[cfg(target_os = "linux")]
mod linux_landlock {
    use anyhow::{Result, bail};
    use std::fs::File;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    use std::path::PathBuf;

    // Identical Linux syscall numbers on x86_64 and aarch64.
    const SYS_LANDLOCK_CREATE_RULESET: i64 = 444;
    const SYS_LANDLOCK_ADD_RULE: i64 = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: i64 = 446;

    const PR_SET_NO_NEW_PRIVS: i32 = 38;
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    const FS_EXECUTE: u64 = 1 << 0;
    const FS_WRITE_FILE: u64 = 1 << 1;
    const FS_READ_FILE: u64 = 1 << 2;
    const FS_READ_DIR: u64 = 1 << 3;
    const FS_REMOVE_DIR: u64 = 1 << 4;
    const FS_REMOVE_FILE: u64 = 1 << 5;
    const FS_MAKE_CHAR: u64 = 1 << 6;
    const FS_MAKE_DIR: u64 = 1 << 7;
    const FS_MAKE_REG: u64 = 1 << 8;
    const FS_MAKE_SOCK: u64 = 1 << 9;
    const FS_MAKE_FIFO: u64 = 1 << 10;
    const FS_MAKE_BLOCK: u64 = 1 << 11;
    const FS_MAKE_SYM: u64 = 1 << 12;
    const FS_REFER: u64 = 1 << 13; // ABI >= 2
    const FS_TRUNCATE: u64 = 1 << 14; // ABI >= 3

    const FS_READ_ONLY_DIR: u64 = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR;
    const FS_FILE_WRITABLE: u64 = FS_READ_FILE | FS_WRITE_FILE | FS_TRUNCATE;

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    unsafe extern "C" {
        fn syscall(num: i64, ...) -> i64;
        fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
        fn close(fd: i32) -> i32;
    }

    pub fn abi_version() -> i64 {
        unsafe {
            syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                0usize,
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION as u64,
            )
        }
    }

    pub fn build_ruleset(
        required_writable: &[PathBuf],
        optional_writable: &[PathBuf],
    ) -> Result<File> {
        let abi = abi_version();
        if abi < 1 {
            bail!(
                "SANDBOX_UNAVAILABLE: Linux Landlock LSM is not enabled in this kernel (abi={abi})"
            );
        }

        let mut handled: u64 = FS_EXECUTE
            | FS_WRITE_FILE
            | FS_READ_FILE
            | FS_READ_DIR
            | FS_REMOVE_DIR
            | FS_REMOVE_FILE
            | FS_MAKE_CHAR
            | FS_MAKE_DIR
            | FS_MAKE_REG
            | FS_MAKE_SOCK
            | FS_MAKE_FIFO
            | FS_MAKE_BLOCK
            | FS_MAKE_SYM;
        if abi >= 2 {
            handled |= FS_REFER;
        }
        if abi >= 3 {
            handled |= FS_TRUNCATE;
        }

        let attr = LandlockRulesetAttr {
            handled_access_fs: handled,
        };
        let ruleset_fd = unsafe {
            syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                &attr as *const LandlockRulesetAttr,
                std::mem::size_of::<LandlockRulesetAttr>(),
                0u64,
            )
        };
        if ruleset_fd < 0 {
            let err = std::io::Error::last_os_error();
            bail!("SANDBOX_UNAVAILABLE: landlock_create_ruleset failed: {err}");
        }
        // Wrap in `File` immediately so any early return closes the fd cleanly.
        let ruleset = unsafe { File::from_raw_fd(ruleset_fd as i32) };

        // 1. Grant read + execute across `/` so interpreters, shared libs, and tools work.
        add_path_rule(ruleset.as_raw_fd(), PathBuf::from("/"), FS_READ_ONLY_DIR & handled)?;

        // 2. Grant full write access ONLY to required writable paths (`cwd`, private scratch dir).
        for p in required_writable {
            let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            let meta = std::fs::metadata(&canon)?;
            let access = if meta.is_dir() {
                handled
            } else {
                FS_FILE_WRITABLE & handled
            };
            add_path_rule(ruleset.as_raw_fd(), canon, access)?;
        }

        // 3. Best-effort write rules for standard device nodes (`/dev/null`, `/dev/zero`, `/dev/pts`).
        for p in optional_writable {
            let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            let Ok(meta) = std::fs::metadata(&canon) else {
                continue;
            };
            let access = if meta.is_dir() {
                handled
            } else {
                FS_FILE_WRITABLE & handled
            };
            let _ = add_path_rule(ruleset.as_raw_fd(), canon, access);
        }

        Ok(ruleset)
    }

    fn add_path_rule(ruleset_fd: i32, path: PathBuf, allowed_access: u64) -> Result<()> {
        let f = File::open(&path)?;
        let rule = LandlockPathBeneathAttr {
            allowed_access,
            parent_fd: f.as_raw_fd(),
        };
        let rc = unsafe {
            syscall(
                SYS_LANDLOCK_ADD_RULE,
                ruleset_fd as i64,
                LANDLOCK_RULE_PATH_BENEATH as u64,
                &rule as *const LandlockPathBeneathAttr,
                0u64,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            bail!(
                "landlock_add_rule failed for '{}': {err}",
                path.display()
            );
        }
        Ok(())
    }

    /// Async-signal-safe confinement applied inside `Command::pre_exec` right before `execve()`.
    pub fn restrict_self_in_child(ruleset_fd: i32) -> std::io::Result<()> {
        let rc1 = unsafe { prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
        if rc1 != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let rc2 = unsafe {
            syscall(
                SYS_LANDLOCK_RESTRICT_SELF,
                ruleset_fd as i64,
                0u64,
            )
        };
        if rc2 != 0 {
            return Err(std::io::Error::last_os_error());
        }
        unsafe {
            let _ = close(ruleset_fd);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_mode_parsing() {
        assert_eq!("off".parse::<SandboxMode>().unwrap(), SandboxMode::DangerFullAccess);
        assert_eq!(
            "workspace-write".parse::<SandboxMode>().unwrap(),
            SandboxMode::WorkspaceWrite
        );
        assert_eq!(
            "read-only".parse::<SandboxMode>().unwrap(),
            SandboxMode::ReadOnly
        );
        assert!("invalid".parse::<SandboxMode>().is_err());
    }
}
