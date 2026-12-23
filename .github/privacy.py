"""Check changed text, paths and commit metadata. Keep private values out of logs."""
import os
import re
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


EMAIL = re.compile(
    rb"[a-z0-9_.+%-]+@(?:gmail|googlemail|outlook|hotmail|icloud|yahoo|live|protonmail|proton)\.(?:com|me)\b",
    re.I,
)
PHONE = re.compile(rb"(?<![\d.])(?:\+?1[ .-]?)?\(?[2-9]\d{2}\)?[ .-][2-9]\d{2}[ .-]\d{4}(?!\d)")
HOME = re.compile(rb"(?<![a-z0-9_.-])(?:[A-Z]:[\\/]|/)(?:Users|home)[\\/]+([a-z0-9_.-]+)[\\/]", re.I)
FILES = re.compile(
    rb"(?:^|/)(?:application_profile\.json|job_search_tracker\.csv|split-identifiers\.txt|"
    rb"seen_jobs\.json|(?:resume|cv|passport|tax.return|bank.statement|cover.letter)[-_ ].*\.(?:pdf|docx))$", re.I
)
issues = set()


def check(line, location):
    if EMAIL.search(line):
        issues.add((location, "personal email"))
    if any(b"555" != re.sub(rb"\D", b"", m[0])[-7:-4] for m in PHONE.finditer(line)):
        issues.add((location, "phone number"))
    if re.search(rb"\b\d{3}-\d{2}-\d{4}\b", line):
        issues.add((location, "government identifier"))
    if re.search(rb"\b\d{1,6} [a-z][a-z .]{1,40} (?:street|road|avenue|lane|drive), [a-z .]+, [a-z]{2} \d{5}\b", line, re.I):
        issues.add((location, "postal address"))
    for match in HOME.finditer(line):
        if match[1].lower() not in (b"user", b"username", b"runner", b"example", b"test", b"alice", b"bob", b"root"):
            issues.add((location, "personal home directory"))


def inspect(commit, parent):
    label = commit[:12]
    check(git("show", "-s", "--format=%ae%n%ce%n%B", commit), label)
    args = [parent, commit] if parent else [commit]
    opts = ["diff-tree", "--root", "--no-commit-id", "-r", "--no-renames", "--no-ext-diff", "--no-textconv"]
    paths = git(*opts, "--name-only", "-z", "--diff-filter=AMT", *args).split(b"\x00")
    for path in paths:
        if FILES.search(path):
            issues.add((label, "private document filename"))
        check(path, label)
    for line in git(*opts, "-p", "-U0", *args).splitlines():
        if line.startswith(b"+"):
            check(line[1:], label)


def main():
    tip = os.environ.get("TIP") or "HEAD"
    base = os.environ.get("BASE", "")
    if base and base.strip("0"):
        commits = git("rev-list", base + ".." + tip).decode().splitlines()
    elif base and not base.strip("0"):
        # A new branch may publish several commits at once.
        default = os.environ.get("DEFAULT_BRANCH")
        if default:
            commits = git("rev-list", "refs/remotes/origin/" + default + ".." + tip).decode().splitlines()
        else:
            commits = []
        if not commits:
            commits = [git("rev-parse", tip).decode().strip()]
    else:
        commits = [git("rev-parse", tip).decode().strip()]
    for commit in commits:
        parents = git("show", "-s", "--format=%P", commit).decode().split()
        inspect(commit, parents[0] if parents else None)
    for label, kind in sorted(issues):
        print(f"::error::{label} contains a possible {kind}. Use synthetic data or GitHub noreply.")
    print(f"Checked {len(commits)} commit(s).")
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
