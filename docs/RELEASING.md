# GitHub release checklist

Publish the contents of **this `fedhar` directory** as the repository root. Do not upload the surrounding historical project, virtual environments, downloaded data or run folders.

1. Create the GitHub repository and upload/commit the tracked source files. No repository URL is hard-coded because the destination has not been chosen.
2. Enable private vulnerability reporting and add a monitored security/conduct contact to the policy files. Configure branch protection requiring CI.
3. Run the Windows/Linux CI matrix and container build. The local validation document distinguishes tested behavior from configured checks.
4. Run `python -m build`, inspect the archive, and install its wheel into a fresh environment. Run the offline demo from that environment.
5. Review LICENSE and dataset attribution; set the real maintainer identity in citation metadata as appropriate. Do not claim a DOI or package-index publication that does not exist.
6. Add repository/documentation URLs to package metadata after creation. Check package-name availability before a future PyPI release.
7. Tag the reviewed commit `v0.1.0`, attach wheel/source archives and their checksums to a GitHub release, and link the validation record. The build itself does not publish anything.

Use `.gitignore` to exclude local artifacts, then inspect `git status` and the proposed diff before pushing. Reports for publication should contain public or synthetic data only. The animation and walkthrough are bundled locally and need no third-party service.

8. After verifying the public release and its install instructions, record the full-screen walkthrough or capture screenshots. Show the install, offline demo, comparison report, and a prediction. Use synthetic inputs, check that the recording contains no private windows or paths, and link the finished media from the README.
