"""User-owned console setup. No credential command-line or environment inputs."""
from __future__ import annotations

from argparse import ArgumentParser
from getpass import GetPassWarning, getpass
from pathlib import Path
import sys
from warnings import catch_warnings, simplefilter

from app.deployment.profiles import DeploymentProfile, DeploymentVault
from app.settings.paths import PATHS
from app.vault.files import read_bytes
from app.vault.profiles import ProfileManager


def main(argv=None):
    parser = ArgumentParser(description="Configure a website deployment in the selected encrypted O.R.S.I. profile.")
    parser.add_argument("profile_json", type=Path, help="Path to a credential-free deployment profile JSON.")
    args = parser.parse_args(argv)
    manager = ProfileManager(PATHS.root)
    if not manager.encrypted:
        print("Select an encrypted O.R.S.I. profile before configuring deployment.", file=sys.stderr)
        return 1
    try:
        profile = DeploymentProfile.model_validate_json(read_bytes(args.profile_json, 16_384))
    except Exception:
        print("The deployment profile is missing or invalid. Check it against the sample.", file=sys.stderr)
        return 1
    print(f"Configure {profile.name} for {profile.target}. The app must be closed.")
    try:
        with catch_warnings():
            simplefilter("error", GetPassWarning)
            session = manager.unlock(getpass("O.R.S.I. profile password: ").encode("utf-8"))
            if not DeploymentVault.eligible(session, PATHS.root):
                print("Choose an encrypted profile stored outside the workspace.", file=sys.stderr)
                return 1
            login = getpass("FTPS username (hidden): ")
            password = getpass("FTPS password (hidden): ")
        DeploymentVault(session, PATHS.root).configure(profile, login, password)
    except (Exception, KeyboardInterrupt):
        print("Deployment setup failed. Check the selected encrypted profile, app lock, and console input.", file=sys.stderr)
        return 1
    finally:
        manager.lock()
    print("Saved to the encrypted profile. Reopen O.R.S.I. to use deploy.verify and deploy.preview.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
