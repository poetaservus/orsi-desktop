# Contributing to O.R.S.I.

Open an issue for reproducible bugs or feature requests using synthetic examples. Discuss larger changes first. Submit one bounded change per pull request. Read [architecture](ARCHITECTURE.md), [setup](docs/getting-started.md), and [security](SECURITY.md) before touching related behavior.

Use an isolated checkout with a disposable profile and workspace. Keep credentials, user data, private audit material, bundled runtimes, model weights, and recordings out of commits. Preserve permission and recipient boundaries, existing copyright notices, and third-party attribution.

Run the public bootstrap before testing. Install the pinned test dependencies outside the managed runtime directory so the installer can continue to verify its contents. Select cases covering the affected boundary. For example, from the checkout root in Command Prompt

    ORSI.cmd --verify-bootstrap
    set "PIP_CONFIG_FILE=NUL"
    runtime\python\python.exe -I -m pip --isolated install --only-binary=:all: --no-deps --require-hashes --target state/pytest-deps -r packaging/public-test.lock
    runtime\python\python.exe -I -B -c "import runpy, sys; sys.path.append('state/pytest-deps'); runpy.run_module('pytest', run_name='__main__')" tests/test_retired_office_history.py --basetemp state/pytest-office-retirement


Use a fresh repository-local temporary directory for each run. Report which cases ran and which live or platform checks remain open. For documentation changes, verify links and commands. Follow the [security reporting process](SECURITY.md) for suspected vulnerabilities or disclosures.
