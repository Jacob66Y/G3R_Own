"""Install repository-local hooks; does not change global Git or contact remotes."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from g3r.research.records import git_command
git = git_command(root)
remotes = subprocess.check_output([*git, "remote"], text=True).splitlines()
if "upstream" not in remotes:
    subprocess.run([*git, "remote", "add", "upstream", "ssh://git@ssh.github.com:443/SG3X/G3R.git"], check=True)
subprocess.run([*git, "config", "core.hooksPath", ".githooks"], check=True)
for hook in (root / ".githooks").iterdir():
    hook.chmod(hook.stat().st_mode | 0o111)
subprocess.run([*git, "remote", "set-url", "--push", "upstream", "DISABLED-USE-REVIEWED-PROMOTION"], check=True)
print("Project-local hooks installed; upstream push disabled. Other projects are unaffected.")
