---
name: publish
description: Publish a new katsustats release to PyPI. Use this when asked to cut a release, bump the package version, create GitHub release notes, or publish katsustats to PyPI.
license: Apache-2.0
---

# Publish katsustats to PyPI

Use this skill when the user wants to publish a new katsustats release.

This repository is a Python package named `katsustats`.

Important repository facts:
- The package version is defined in `src/katsustats/__init__.py` as `__version__`.
- `pyproject.toml` uses dynamic versioning via `[tool.hatch.version] path = "src/katsustats/__init__.py"`.
- Publishing a GitHub release triggers two workflows:
  - `.github/workflows/publish.yml` builds with `uv build` and uploads to PyPI with trusted publishing.
  - `.github/workflows/release-binaries.yml` builds the standalone CLI and attaches `katsustats-linux-x86_64`, `katsustats-macos-arm64` and `katsustats-windows-x86_64.exe` to the release.
- `CHANGELOG.md` follows Keep a Changelog; unreleased entries sit under `[Unreleased]`.
- `uv.lock` does not record the katsustats version, so a bump needs no re-lock.
- The default branch is `main`.

Follow this process exactly.

## 1. Determine the new version

1. Run `git fetch --tags origin main` first. A fresh clone may have no tags, which looks like "never released".
2. Read the current version from `src/katsustats/__init__.py`.
3. If the user explicitly provided a version, use it.
4. Otherwise, inspect commits since the latest release tag, plus `[Unreleased]` in `CHANGELOG.md`, and choose the bump level:
   - **patch** (`x.y.Z`): bug fixes only, internal cleanups, no new public API.
   - **minor** (`x.Y.0`): new public functions, new features, backward-compatible enhancements. While the version is `0.x`, breaking changes also ship as a minor (0.13.0 did); say so in the rationale and list them first in the notes.
   - **major** (`X.0.0`): breaking public API changes once the package is at 1.0 or later. Going to 1.0.0 is the user's decision; don't propose it only because a change is breaking.
5. Base the rationale on actual commits, not assumptions.
6. Check that CI is green on the `main` commit you will release. If it isn't, stop and report it.

## 2. Confirm before making changes

Before editing files, committing, pushing, or creating a release:
- State the current version, proposed new version, and bump rationale in one sentence.
- Ask the user to confirm.
- Stop and wait for confirmation.

Never perform the publish steps without explicit confirmation.

## 3. Update the changelog and bump the version

After confirmation:
1. In `CHANGELOG.md`, move the `[Unreleased]` entries under a new `## [<new_version>] — YYYY-MM-DD` heading and leave `[Unreleased]` empty above it. Check the entries against the commits since the last tag: add missing user-facing changes, and drop entries that already shipped in an earlier release.
2. Update `src/katsustats/__init__.py` so `__version__` matches the new version.
3. Keep the change minimal.

## 4. Commit and push

Make two commits, in this order:
1. `CHANGELOG.md` only: `docs: changelog for <new_version>`
2. `src/katsustats/__init__.py` only: `chore: bump version to <new_version>`

Then push to `origin main`.

Before committing, check whether the working tree contains unrelated changes. If it does, warn the user and avoid including unrelated files unless they explicitly ask for that.

## 5. Build release notes

1. Start from the new `CHANGELOG.md` section and shorten it. Check it against the commits since the latest release tag.
2. Leave out the changelog and version-bump commits.
3. Group the notes into concise sections, in this order, and omit empty ones:
   - Breaking changes (say what the caller must change)
   - Features
   - Fixes
   - Performance
   - Docs
   - Maintenance
4. Keep the notes short and user-facing.
5. End with a link to `CHANGELOG.md` for the details.

## 6. Create the GitHub release

Create a GitHub release with:
- Tag: `v<new_version>`
- Title: `v<new_version>`
- Target: `main`
- Notes: the release notes you prepared

This release triggers `publish.yml` (PyPI upload) and `release-binaries.yml` (CLI binaries). A version uploaded to PyPI can't be replaced, so a mistake found later needs a new version.

## 7. Finish clearly

After the release is created:
- Return the GitHub release URL.
- Check that both workflows succeed, or remind the user to watch them in the Actions tab.
- If release creation fails, report the failure briefly and include the next actionable step.

## Operational guidance

- Prefer reading the repository state directly instead of guessing.
- Use git tags and commit history to justify the version bump.
- Do not change any files other than `CHANGELOG.md` and the version file unless the user asks.
- Keep responses short and action-oriented.

## Example prompts

- `Use the /publish skill to cut the next PyPI release for katsustats.`
- `Use the /publish skill and release version 0.14.0.`
- `Publish katsustats to PyPI.`
