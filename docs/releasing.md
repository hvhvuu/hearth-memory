# Releasing hearthmem

When a GitHub release is published, [`.github/workflows/release.yml`](../.github/workflows/release.yml) builds hearthmem and publishes it to PyPI. It uses PyPI trusted publishing, so no API token is stored in the repository.

**PyPI never takes the same version twice.** Once a file for a version is uploaded, that version number is used up for good, even if the files are deleted or the release is removed. A mistake can be yanked, which hides it from `pip install hearthmem` but keeps it installable by exact pin. The fix always ships under a new version.

## What the workflow does

1. **check, test, build** (no publish rights):
   - Fails unless the release tag is `vX.Y.Z` and matches `__version__` in `src/hearthmem/_version.py` and `version:` in `plugin.yaml`.
   - Installs `.[dev,mcp]` and runs the test suite on Ubuntu, Python 3.12. The release checks out the tag, which should already have passed the full CI matrix on main.
   - Builds the sdist and wheel, then runs `twine check --strict`.
2. **publish to PyPI**: downloads those files and uploads them with `pypa/gh-action-pypi-publish`. Only this job gets `id-token: write`. It has no environment and no secret.

Nothing is uploaded unless the whole first job passes.

## One-time setup on PyPI

hearthmem 0.3.1 is already on PyPI, uploaded by hand. Add the workflow as a trusted publisher of that project:

PyPI → Your projects → hearthmem → Manage → Publishing → Add a new publisher → GitHub:

| Field | Value |
| --- | --- |
| Owner | `hvhvuu` |
| Repository name | `hearth-memory` |
| Workflow name | `release.yml` |
| Environment name | *(leave empty)* |

The workflow uses no GitHub environment, so the environment field must stay empty. If an environment is added to the publish job later, set the same name here. If the workflow file is renamed, update the publisher too, or the upload is refused.

## Each release

1. **Prepare it on a branch.** Use a version PyPI hasn't seen (see the top of this page); 0.3.1 is already taken.
   - Set the version in `src/hearthmem/_version.py` and `plugin.yaml`.
   - In `CHANGELOG.md`, change `## vX.Y.Z (unreleased)` to `## vX.Y.Z (YYYY-MM-DD)`.
2. **Open a PR to main** and merge it once CI passes on Windows and Linux.
3. **Create the release** from main, with tag `vX.Y.Z`:

   ```bash
   gh release create vX.Y.Z --target main --title "vX.Y.Z" --notes-file notes.md
   ```

   Or use GitHub → Releases → Draft a new release, then Publish. Saving a draft doesn't run the workflow; publishing it does. A release marked as a pre-release runs it too, so use a draft to stage one.
4. **Watch the run:** `gh run watch`, or the Actions tab → Release.
5. **Check PyPI:** https://pypi.org/project/hearthmem/ should show the new version. In a clean venv:

   ```bash
   pip install "hearthmem[mcp]==X.Y.Z"
   hearth --version
   ```

Hermes users install with `hermes plugins install hvhvuu/hearth-memory`, which installs from git, not PyPI.

## If it fails

- **In "check, test, build"** (tag mismatch, failing test, bad metadata): nothing was uploaded, and the version is still free.
  1. Delete the release and its tag: `gh release delete vX.Y.Z --cleanup-tag`.
  2. Fix the problem on main.
  3. Create the release again.
- **In "publish to PyPI":**
  - If the log says the publisher isn't trusted, nothing was uploaded. Check the publisher settings above, then re-run the failed job from the Actions tab.
  - If the log says the file already exists, that version is used up. Bump to the next patch version and release that.
- **Published, but broken:** yank it on PyPI (Manage → the release → Options → Yank), then fix it in a new patch release. The same version number can't be uploaded again.
