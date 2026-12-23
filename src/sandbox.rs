//! Fail-closed OS-level process confinement seam (inspired by `ctx.sandbox.confine`).
//!
//! Zero external crates:
//! - **Linux (6.2+, Landlock ABI ≥ 3):** Native in-kernel **Landlock LSM**
//!   (`landlock_create_ruleset`, `landlock_add_rule`, `landlock_restrict_self`) applied via
//!   `pre_exec` on the child process and irreversibly inherited by every subprocess/grandchild it
//!   spawns. Requires ABI ≥ 3 so `FS_TRUNCATE` is enforced alongside write restrictions.
//! - **macOS:** Native XNU **Seatbelt** (`/usr/bin/sandbox-exec`) with a deny-by-default
//!   (`(deny default)`) parameterized SBPL profile (`-D W0=<canonical_path>`) irreversibly
//!   inherited by every child process.
//! - **Fail-closed:** When `SandboxMode::WorkspaceWrite` or `SandboxMode::ReadOnly` is requested
//!   and the host OS cannot enforce confinement, returns `SANDBOX_UNAVAILABLE` instead of silently
//!   executing unconfined!

use anyhow::Result;
#[cfg(not(target_os = "linux"))]
use anyhow::bail;
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use tokio::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    /// No OS sandbox confinement (default for trusted local workspaces).
    #[default]
    DangerFullAccess,
    /// OS-enforced confinement: read-only filesystem everywhere except `<cwd>`, a private `0700`
    /// `TMPDIR` scratch dir, `/dev/null`, and explicit extra writable paths.
    WorkspaceWrite,
    /// OS-enforced confinement: read-only everywhere (including `<cwd>`); writes allowed only to
    /// the private `0700` `TMPDIR` scratch dir, `/dev/null`, and explicit extra writable paths.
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

impl SandboxGuard {
    fn empty() -> Self {
        Self {
            #[cfg(target_os = "linux")]
            _ruleset_file: None,
        }
    }
}

/// Human-readable status of OS sandboxing on this host (shown in `seffle doctor`).
pub fn backend_status() -> String {
    #[cfg(target_os = "linux")]
    {
        let abi = linux_landlock::abi_version();
        if abi >= 3 {
            return format!("ok (Linux Landlock ABI v{abi})");
        }
        if abi >= 1 {
            return format!(
                "unavailable (Linux Landlock ABI v{abi} lacks FS_TRUNCATE; requires ABI >= 3 / Linux 6.2+)"
            );
        }
        return "unavailable (Linux kernel lacks Landlock LSM)".to_string();
    }
    #[cfg(target_os = "macos")]
    {
        if Path::new("/usr/bin/sandbox-exec").is_file() {
            return "ok (macOS Seatbelt sandbox-exec)".to_string();
        }
        return "unavailable (/usr/bin/sandbox-exec missing)".to_string();
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        "unavailable (OS sandbox supported on Linux 6.2+ Landlock and macOS Seatbelt)".to_string()
    }
}

/// Create a `0700` session/worker-private scratch directory for confined `TMPDIR` usage.
/// Canonicalized immediately so macOS `/var/folders` symlinks resolve to `/private/var/folders`
/// for Seatbelt vnode matching.
pub fn make_private_scratch_dir(prefix: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4().simple()));
    ensure_private_dir(&dir)?;
    Ok(std::fs::canonicalize(&dir).unwrap_or(dir))
}

/// Ensure a private `0700` directory exists (used by `make_private_scratch_dir` and self-healing
/// REPL respawns if confined code deleted its own `$TMPDIR`).
pub fn ensure_private_dir(dir: &Path) -> Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Write a host-owned file safely without following symlinks (`O_NOFOLLOW` on Linux/macOS).
pub fn write_file_nofollow(path: &Path, content: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        opts.custom_flags(0o400000); // O_NOFOLLOW
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        opts.custom_flags(0o100000); // O_NOFOLLOW
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0100); // O_NOFOLLOW
    }
    let mut f = opts.open(path)?;
    f.write_all(content)?;
    Ok(())
}

/// Build a `tokio::process::Command` with fail-closed OS confinement applied.
///
/// The returned `SandboxGuard` MUST be kept alive until `cmd.spawn()` returns so any kernel
/// ruleset descriptor stays open across `fork()`/`pre_exec()`.
///
/// Unlike coarse `/tmp` allowlists, confined processes only get write access to `cwd` (in
/// `WorkspaceWrite`), the private `scratch_dir` (exposed via `TMPDIR`), explicit `extra_writable`
/// paths, and standard device nodes (`/dev/null`, `/dev/zero`, PTY devices) — keeping the rest
/// of `/tmp` and the host filesystem strictly read-only.
pub fn confined_command<S, I, A>(
    program: S,
    args: I,
    cwd: &Path,
    scratch_dir: Option<&Path>,
    extra_writable: &[PathBuf],
    mode: SandboxMode,
) -> Result<(Command, SandboxGuard)>
where
    S: AsRef<OsStr>,
    I: IntoIterator<Item = A>,
    A: AsRef<OsStr>,
{
    if !mode.is_confined() {
        let mut cmd = Command::new(program);
        cmd.args(args);
        return Ok((cmd, SandboxGuard::empty()));
    }

    #[cfg(target_os = "linux")]
    {
        let mut cmd = Command::new(program);
        cmd.args(args);
        let mut required_writable = Vec::new();
        if mode == SandboxMode::WorkspaceWrite {
            required_writable.push(cwd.to_path_buf());
        }
        if let Some(scratch) = scratch_dir {
            ensure_private_dir(scratch)?;
            let canon = std::fs::canonicalize(scratch).unwrap_or_else(|_| scratch.to_path_buf());
            cmd.env("TMPDIR", &canon);
            required_writable.push(canon);
        }
        for p in extra_writable {
            required_writable.push(p.clone());
        }
        let optional_writable = vec![
            PathBuf::from("/dev/null"),
            PathBuf::from("/dev/zero"),
            PathBuf::from("/dev/tty"),
            PathBuf::from("/dev/ptmx"),
            PathBuf::from("/dev/pts"),
        ];
        let ruleset = linux_landlock::build_ruleset(&required_writable, &optional_writable)?;
        use std::os::unix::io::AsRawFd;
        let fd = ruleset.as_raw_fd();
        unsafe {
            cmd.pre_exec(move || linux_landlock::restrict_self_in_child(fd));
        }
        return Ok((
            cmd,
            SandboxGuard {
                _ruleset_file: Some(ruleset),
            },
        ));
    }

    #[cfg(target_os = "macos")]
    {
        const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";
        if !Path::new(SANDBOX_EXEC).is_file() {
            bail!(
                "SANDBOX_UNAVAILABLE: OS-level `--sandbox {}` requires {SANDBOX_EXEC}, which was not found.",
                mode.as_str()
            );
        }

        let mut writable_entries: Vec<(PathBuf, bool)> = Vec::new();
        if mode == SandboxMode::WorkspaceWrite {
            let canon = std::fs::canonicalize(cwd)?;
            let is_dir = std::fs::metadata(&canon)?.is_dir();
            writable_entries.push((canon, is_dir));
        }
        let mut tmpdir_env: Option<PathBuf> = None;
        if let Some(scratch) = scratch_dir {
            ensure_private_dir(scratch)?;
            let canon = std::fs::canonicalize(scratch)?;
            let is_dir = std::fs::metadata(&canon)?.is_dir();
            tmpdir_env = Some(canon.clone());
            writable_entries.push((canon, is_dir));
        }
        for p in extra_writable {
            let canon = std::fs::canonicalize(p)?;
            let is_dir = std::fs::metadata(&canon)?.is_dir();
            writable_entries.push((canon, is_dir));
        }

        let (profile, params) = build_macos_seatbelt_profile(&writable_entries)?;
        let mut cmd = Command::new(SANDBOX_EXEC);
        for kv in params {
            cmd.arg("-D").arg(kv);
        }
        cmd.arg("-p").arg(profile);
        cmd.arg("--");
        cmd.arg(program);
        cmd.args(args);
        if let Some(tmp) = tmpdir_env {
            cmd.env("TMPDIR", tmp);
        }
        return Ok((cmd, SandboxGuard::empty()));
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (program, args, cwd, scratch_dir, extra_writable);
        bail!(
            "SANDBOX_UNAVAILABLE: OS-level `--sandbox {}` requires Linux Landlock (6.2+, ABI >= 3) or macOS Seatbelt. Run inside Linux/WSL2, macOS, or a container, or omit `--sandbox`.",
            mode.as_str()
        );
    }
}

/// Pure deny-by-default Seatbelt SBPL profile + `-D` parameter builder.
/// Compiled on all platforms so its output is unit-tested everywhere (including Linux CI).
///
/// Security model:
/// - `(deny default)` blocks Mach/XPC escapes (`cfprefsd`/`defaults write`, `launchservicesd`/
///   `open`, `launchd`, AppleEvents/`osascript`) and all unpermitted filesystem writes.
/// - Explicitly permits process execution/forking, reads, sysctls, PTYs, POSIX shared memory,
///   minimal core runtime Mach services, and outbound/loopback networking (matching Linux
///   Landlock's filesystem-write confinement scope).
/// - Paths are bound via `-D W{i}=<canonical_path>` (`(param "W{i}")`) rather than interpolated
///   into SBPL source, making quotes, spaces, and parens in paths immune to SBPL injection.
#[allow(dead_code)]
fn build_macos_seatbelt_profile(writable_paths: &[(PathBuf, bool)]) -> Result<(String, Vec<String>)> {
    let mut profile = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow process-exec)\n\
         (allow process-fork)\n\
         (allow process-info* (target same-sandbox))\n\
         (allow signal (target same-sandbox))\n\
         (allow sysctl-read)\n\
         (allow file-read*)\n\
         (allow file-ioctl)\n\
         (allow pseudo-tty)\n\
         (allow ipc-posix-shm*)\n\
         (allow network*)\n\
         (allow mach-lookup\n\
           (global-name \"com.apple.system.logger\")\n\
           (global-name \"com.apple.system.notification_center\")\n\
           (global-name \"com.apple.SystemConfiguration.configd\")\n\
           (global-name \"com.apple.SecurityServer\")\n\
           (global-name \"com.apple.trustd.agent\")\n\
           (global-name \"com.apple.CoreServices.coreservicesd\")\n\
         )\n\
         (allow file-write*\n\
           (literal \"/dev/null\")\n\
           (literal \"/dev/zero\")\n\
           (literal \"/dev/dtracehelper\")\n\
           (literal \"/dev/tty\")\n\
           (literal \"/dev/ptmx\")\n\
           (regex #\"^/dev/ttys[0-9]+$\")\n",
    );
    let mut params = Vec::with_capacity(writable_paths.len());
    for (idx, (path, is_dir)) in writable_paths.iter().enumerate() {
        let s = path.to_str().ok_or_else(|| {
            anyhow::anyhow!(
                "SANDBOX_UNAVAILABLE: non-UTF-8 writable path cannot be passed to macOS sandbox-exec: {}",
                path.display()
            )
        })?;
        if s.contains('\0') {
            anyhow::bail!("SANDBOX_UNAVAILABLE: NUL byte in sandbox writable path");
        }
        let key = format!("W{idx}");
        let matcher = if *is_dir { "subpath" } else { "literal" };
        profile.push_str(&format!("  ({matcher} (param \"{key}\"))\n"));
        params.push(format!("{key}={s}"));
    }
    profile.push_str(")\n");
    Ok((profile, params))
}

#[cfg(target_os = "linux")]
mod linux_landlock {
    use anyhow::{Result, bail};
    use std::ffi::{CString, c_char, c_int, c_long, c_ulong};
    use std::fs::File;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    use std::path::PathBuf;

    // Identical Linux syscall numbers on x86_64 and aarch64.
    const SYS_LANDLOCK_CREATE_RULESET: c_long = 444;
    const SYS_LANDLOCK_ADD_RULE: c_long = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: c_long = 446;

    const PR_SET_NO_NEW_PRIVS: c_int = 38;
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    // Identical on Linux x86_64 and aarch64.
    const O_PATH: c_int = 0o10000000;
    const O_CLOEXEC: c_int = 0o2000000;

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
        fn syscall(num: c_long, ...) -> c_long;
        fn prctl(
            option: c_int,
            arg2: c_ulong,
            arg3: c_ulong,
            arg4: c_ulong,
            arg5: c_ulong,
        ) -> c_int;
        fn open(path: *const c_char, flags: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    pub fn abi_version() -> i64 {
        unsafe {
            syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                0usize,
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION as c_ulong,
            ) as i64
        }
    }

    pub fn build_ruleset(
        required_writable: &[PathBuf],
        optional_writable: &[PathBuf],
    ) -> Result<File> {
        let abi = abi_version();
        if abi < 3 {
            bail!(
                "SANDBOX_UNAVAILABLE: Linux Landlock ABI >= 3 (Linux 6.2+, required for FS_TRUNCATE) is not enabled in this kernel (abi={abi})"
            );
        }

        let handled: u64 = FS_EXECUTE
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
            | FS_MAKE_SYM
            | FS_REFER
            | FS_TRUNCATE;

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
        add_path_rule(
            ruleset.as_raw_fd(),
            PathBuf::from("/"),
            FS_READ_ONLY_DIR & handled,
        )?;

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

        // 3. Best-effort write rules for standard device nodes (`/dev/null`, `/dev/ptmx`, `/dev/tty`, etc.).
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
        let c_path = CString::new(path.as_os_str().as_bytes())?;
        // Open with `O_PATH | O_CLOEXEC` so device nodes like `/dev/ptmx` and `/dev/tty` can be
        // referenced in Landlock rules without allocating a live PTY or failing with `ENXIO`.
        let raw_fd = unsafe { open(c_path.as_ptr(), O_PATH | O_CLOEXEC) };
        if raw_fd < 0 {
            let err = std::io::Error::last_os_error();
            bail!("open(O_PATH) failed for '{}': {err}", path.display());
        }
        let f = unsafe { File::from_raw_fd(raw_fd) };
        let rule = LandlockPathBeneathAttr {
            allowed_access,
            parent_fd: f.as_raw_fd(),
        };
        let rc = unsafe {
            syscall(
                SYS_LANDLOCK_ADD_RULE,
                ruleset_fd as c_long,
                LANDLOCK_RULE_PATH_BENEATH as c_ulong,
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
        let rc2 = unsafe { syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd as c_long, 0u64) };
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
        assert_eq!(
            "off".parse::<SandboxMode>().unwrap(),
            SandboxMode::DangerFullAccess
        );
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

    #[test]
    fn macos_seatbelt_profile_uses_deny_default_parameterized_rules_and_rejects_nul() {
        let (profile, params) = build_macos_seatbelt_profile(&[
            (PathBuf::from("/Users/dev/My \"Weird\" (Repo)"), true),
            (PathBuf::from("/private/var/folders/ab/tmp/seffle-py-1"), true),
            (PathBuf::from("/private/tmp/single.log"), false),
        ])
        .unwrap();

        assert!(profile.starts_with("(version 1)\n(deny default)\n"));
        assert!(!profile.contains("(allow default)"));
        assert!(!profile.contains("cfprefsd"));
        assert!(!profile.contains("launchservicesd"));
        assert!(profile.contains("(literal \"/dev/null\")"));
        assert!(profile.contains("(subpath (param \"W0\"))"));
        assert!(profile.contains("(subpath (param \"W1\"))"));
        assert!(profile.contains("(literal (param \"W2\"))"));
        // Directory name with quotes/parens must NEVER appear raw inside SBPL source!
        assert!(!profile.contains("Weird"));
        assert_eq!(
            params,
            vec![
                "W0=/Users/dev/My \"Weird\" (Repo)".to_string(),
                "W1=/private/var/folders/ab/tmp/seffle-py-1".to_string(),
                "W2=/private/tmp/single.log".to_string(),
            ]
        );

        // NUL byte in path must fail closed!
        assert!(
            build_macos_seatbelt_profile(&[(PathBuf::from("/tmp/bad\0path"), true)]).is_err()
        );
    }
}
