# Local SSH setup verified

Verified on 2026-11-12, America/New_York.

The existing key is located at
`$HOME\.ssh\primeintellect_ed25519`.
The shorter path `$HOME\.ssh\primeintellect` does not exist.

Windows' OpenSSH Authentication Agent was disabled and stopped. It is now
running, with automatic startup. The existing Prime key was loaded using the
standard Windows command, without an expiration option. An independent
`ssh-add -T` sign-and-verify test against the public key returned exit code 0.
The fingerprint matches the public identity previously accepted by Prime's pod.

The agent's rejection during loading was resolved by removing the `-t 8h`
option I had added. Windows' agent has a documented incompatibility with
constrained lifetimes: [Win32-OpenSSH issue 1510](https://github.com/PowerShell/Win32-OpenSSH/issues/1510).

No private-key contents were inspected, displayed, copied into the project,
or stored in `.env`. OpenSSH handled key loading and signing. Any passphrase
was entered directly in a local PowerShell window.

Before creating a paid disk or GPU, the allocation script now requires a
successful local signing test. This check uses only the public-key file and
the agent. A new server connection has not yet been tested; no new resources
were rented during this SSH repair.

To verify the agent again:

```powershell
python scripts/check_local_ssh.py
```

If the key ever needs reloading, use the same user account:

```powershell
ssh-add "$HOME\.ssh\primeintellect_ed25519"
```
