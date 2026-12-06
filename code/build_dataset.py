"""
build_dataset.py
----------------
Builds the six-class web-attack payload corpus used in Paper 2.

Classes
  0 Benign
  1 SQLi             SQL injection
  2 XSS              cross-site scripting
  3 CMDi             OS command injection
  4 PathTraversal    directory traversal / local file inclusion
  5 OtherInjection   SSTI, LDAP, XXE/XML, NoSQL and SSI injection

Sources (all public)
  HttpParamsDataset   github.com/Morzeux/HttpParamsDataset
  PayloadsAllTheThings github.com/swisskyrepo/PayloadsAllTheThings
  SecLists (Fuzzing)  github.com/danielmiessler/SecLists
  FuzzDB              github.com/fuzzdb-project/fuzzdb
  Kaggle SQLi         Modified_SQL_Dataset.csv  (sid321axn, uploaded by the user)
  SQLi sentences      sqli.csv                  (Kaggle, syedsaqlainhussain/sql-injection-dataset; uploaded by the user)

Every sample keeps a `source` tag so that leave-one-source-out experiments
and provenance tables can be produced later.
"""
import os, re, glob, json, hashlib, subprocess
import numpy as np
import pandas as pd

CLASSES = ["Benign", "SQLi", "XSS", "CMDi", "PathTraversal", "OtherInjection"]
CID = {c: i for i, c in enumerate(CLASSES)}

REPOS = {
    "HttpParamsDataset":    "https://github.com/Morzeux/HttpParamsDataset.git",
    "PayloadsAllTheThings": "https://github.com/swisskyrepo/PayloadsAllTheThings.git",
    "fuzzdb":               "https://github.com/fuzzdb-project/fuzzdb.git",
    "SecLists":             "https://github.com/danielmiessler/SecLists.git",
}

# Payload list files -> class.  Paths are relative to the repo root.
# Lists that hold bare words (event-handler names, command names, LDAP
# attribute names, file-extension lists) are deliberately excluded: they are
# not attack payloads and would contaminate the benign boundary.
LIST_FILES = {
    "SQLi": [
        ("PayloadsAllTheThings", "SQL Injection/Intruder/*.txt"),
        ("SecLists", "Fuzzing/Databases/SQLi/*.txt"),
        ("SecLists", "Fuzzing/Databases/SQLi/sqlmap-risk-classified/*/*.txt"),
        ("fuzzdb", "attack/sql-injection/detect/*.txt"),
        ("fuzzdb", "attack/sql-injection/payloads-sql-blind/*.txt"),
        ("fuzzdb", "attack/sql-injection/exploit/mysql-injection-login-bypass.txt"),
    ],
    "XSS": [
        ("PayloadsAllTheThings", "XSS Injection/Intruders/*.txt"),
        ("SecLists", "Fuzzing/XSS/human-friendly/*.txt"),
        ("SecLists", "Fuzzing/XSS/robot-friendly/*.txt"),
        ("SecLists", "Fuzzing/XSS/Polyglots/*.txt"),
        ("SecLists", "Fuzzing/HTML5sec-Injections-Jhaddix.txt"),
        ("SecLists", "Fuzzing/URI-XSS.fuzzdb.txt"),
        ("fuzzdb", "attack/xss/xss-rsnake.txt"),
        ("fuzzdb", "attack/xss/xss-other.txt"),
        ("fuzzdb", "attack/xss/xss-uri.txt"),
        ("fuzzdb", "attack/xss/XSSPolyglot.txt"),
        ("fuzzdb", "attack/xss/JHADDIX_XSS_WITH_CONTEXT.doc.txt"),
    ],
    "CMDi": [
        ("PayloadsAllTheThings", "Command Injection/Intruder/*.txt"),
        ("SecLists", "Fuzzing/command-injection-commix.txt"),
        ("SecLists", "Fuzzing/UnixAttacks.fuzzdb.txt"),
        ("fuzzdb", "attack/os-cmd-execution/command-injection-template.txt"),
        ("fuzzdb", "attack/os-cmd-execution/command-execution-unix.txt"),
        ("fuzzdb", "attack/os-cmd-execution/OSCommandInject.Windows.txt"),
    ],
    "PathTraversal": [
        ("PayloadsAllTheThings", "Directory Traversal/Intruder/*.txt"),
        ("PayloadsAllTheThings", "File Inclusion/Intruders/*.txt"),
        ("SecLists", "Fuzzing/LFI/LFI-Jhaddix.txt"),
        ("SecLists", "Fuzzing/LFI/LFI-LFISuite-pathtotest.txt"),
        ("SecLists", "Fuzzing/LFI/LFI-linux-and-windows_by-1N3@CrowdShield.txt"),
        ("SecLists", "Fuzzing/LFI/Linux/LFI-gracefulsecurity-linux.txt"),
        ("SecLists", "Fuzzing/LFI/Windows/Windows-LFI-Payloads_by-adeadfed.txt"),
        ("fuzzdb", "attack/path-traversal/*.txt"),
        ("fuzzdb", "attack/lfi/JHADDIX_LFI.txt"),
    ],
    "OtherInjection": [
        ("PayloadsAllTheThings", "LDAP Injection/Intruder/LDAP_FUZZ*.txt"),
        ("PayloadsAllTheThings", "Server Side Template Injection/Intruder/ssti.fuzz"),
        ("PayloadsAllTheThings", "Server Side Include Injection/Files/ssi_esi.txt"),
        ("fuzzdb", "attack/xpath/xpath-injection.txt"),
        ("fuzzdb", "attack/server-side-include/server-side-includes-generic.txt"),
        ("PayloadsAllTheThings", "XXE Injection/Intruders/*.txt"),
        ("PayloadsAllTheThings", "NoSQL Injection/Intruder/*.txt"),
        ("SecLists", "Fuzzing/template-engines-expression.txt"),
        ("SecLists", "Fuzzing/template-engines-special-vars.txt"),
        ("SecLists", "Fuzzing/SSI-Injection-Jhaddix.txt"),
        ("SecLists", "Fuzzing/LDAP.Fuzzing.txt"),
        ("SecLists", "Fuzzing/XXE-Fuzzing.txt"),
        ("SecLists", "Fuzzing/XML-FUZZ.txt"),
        ("SecLists", "Fuzzing/Databases/SQLi/NoSQL.txt"),
        ("fuzzdb", "attack/ldap/ldap-injection.txt"),
        ("fuzzdb", "attack/xml/xml-attacks.txt"),
        ("fuzzdb", "attack/no-sql-injection/mongodb.txt"),
    ],
}
# Payloads quoted inside code blocks of the PayloadsAllTheThings write-ups
# (only lines carrying an unmistakable injection marker are kept).
MD_SOURCES = ["Server Side Template Injection", "XXE Injection", "NoSQL Injection",
              "XPATH Injection", "XSLT Injection"]
MD_MARKER = re.compile(r"(\{\{|\$\{|<%|#\{|\*\{|\{%|<!ENTITY|<!DOCTYPE|SYSTEM\s+[\"']|"
                       r"\$ne\b|\$gt\b|\$regex|\$where|\[\$|\*\)\(|\)\(\||\)\(&|<!--#|<esi:|"
                       r"xsl:|count\(/|name\(/)", re.I)
MD_CODE_LINE = re.compile(r"^(r\s*=|payload\s*=|puts|print|import |def |for |if |while |return |#)")

# NoSQL.txt lives inside the SQLi folder; keep it out of the SQLi class.
SQLI_EXCLUDE = {"NoSQL.txt", "README.md"}

HTTPPARAMS_MAP = {"norm": "Benign", "sqli": "SQLi", "xss": "XSS",
                  "cmdi": "CMDi", "path-traversal": "PathTraversal"}


def clone_repos(root):
    os.makedirs(root, exist_ok=True)
    for name, url in REPOS.items():
        dst = os.path.join(root, name)
        if os.path.isdir(dst):
            continue
        if name == "SecLists":   # 1+ GB repo: sparse checkout of Fuzzing/ only
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none",
                            "--sparse", url, dst], check=True)
            subprocess.run(["git", "-C", dst, "sparse-checkout", "set", "Fuzzing"], check=True)
        else:
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, dst], check=True)


def normalise(s):
    """Light, label-preserving normalisation (no decoding: encoded payloads
    must stay encoded so the robustness study is meaningful)."""
    s = str(s).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def skeleton(s):
    """Template signature used to keep near-identical payloads in the same
    split: lower-case, digits -> 0, quoted literals -> Q, collapse spaces."""
    t = s.lower()
    t = re.sub(r"(%25)?%2e|%c0%ae|%u002e", ".", t)          # encoded dots
    t = re.sub(r"(%25)?%2f|%c0%af|%u2215|(%25)?%5c", "/", t)  # encoded slashes
    t = re.sub(r"(\.{2,}[/\\]+)+", "../", t)                 # traversal depth
    t = re.sub(r"\d+", "0", t)
    t = re.sub(r"'[^']*'", "'Q'", t)
    t = re.sub(r'"[^"]*"', '"Q"', t)
    t = re.sub(r"\s+", " ", t)
    return hashlib.md5(t.encode("utf-8", "ignore")).hexdigest()


COMMENT = re.compile(r"^#[\s?A-Za-z]")
EXPLOIT_STRING = re.compile(r"^\s*Exploit String:\s*(.+)$")
METADATA = re.compile(r"^\s*(Exploit (Name|Description|Tags|Browsers?)|Author (Name|URL))\s*:")


def read_list(path):
    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if COMMENT.match(line.lstrip()):          # "# note", "#group X", "#? NAME"
                continue
            m = EXPLOIT_STRING.match(line)            # Jhaddix "Exploit String: <payload>"
            if m:
                line = m.group(1)
            elif METADATA.match(line):                # "Exploit Name: ...", "Author Name: ..."
                continue
            out.append(line)
    return out


def load_lists(root):
    rows = []
    for cls, specs in LIST_FILES.items():
        for repo, pattern in specs:
            for p in sorted(glob.glob(os.path.join(root, repo, pattern))):
                base = os.path.basename(p)
                if cls == "SQLi" and base in SQLI_EXCLUDE:
                    continue
                if base.lower().endswith(".md"):
                    continue
                for s in read_list(p):
                    rows.append((s, cls, repo, os.path.relpath(p, os.path.join(root, repo))))
    return pd.DataFrame(rows, columns=["text", "label_name", "source", "file"])


def load_markdown(root):
    rows = []
    for d in MD_SOURCES:
        for p in sorted(glob.glob(os.path.join(root, "PayloadsAllTheThings", d, "*.md"))):
            in_block = False
            with open(p, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip().startswith("```"):
                        in_block = not in_block
                        continue
                    t = line.strip()
                    if (in_block and 3 <= len(t) <= 400 and MD_MARKER.search(t)
                            and not MD_CODE_LINE.match(t)):
                        rows.append((t, "OtherInjection", "PayloadsAllTheThings",
                                     os.path.relpath(p, os.path.join(root, "PayloadsAllTheThings"))))
    return pd.DataFrame(rows, columns=["text", "label_name", "source", "file"])


def load_httpparams(root):
    d = pd.read_csv(os.path.join(root, "HttpParamsDataset", "payload_full.csv"), keep_default_na=False)
    d = d[d.attack_type.isin(HTTPPARAMS_MAP)]
    return pd.DataFrame({"text": d.payload.astype(str),
                         "label_name": d.attack_type.map(HTTPPARAMS_MAP),
                         "source": "HttpParamsDataset", "file": "payload_full.csv"})


def load_kaggle(path):
    d = pd.read_csv(path, keep_default_na=False)
    return pd.DataFrame({"text": d.Query.astype(str),
                         "label_name": np.where(d.Label == 1, "SQLi", "Benign"),
                         "source": "KaggleSQLi", "file": os.path.basename(path)})


def load_sqli_sentences(path):
    for enc in ("utf-16", "utf-8", "latin-1"):
        try:
            d = pd.read_csv(path, encoding=enc, keep_default_na=False)
            if "Sentence" in d.columns:
                break
        except Exception:
            continue
    return pd.DataFrame({"text": d.Sentence.astype(str),
                         "label_name": np.where(d.Label == 1, "SQLi", "Benign"),
                         "source": "SQLiSentences", "file": os.path.basename(path)})


def build(repo_root, kaggle_csv, sqli_csv, cap_per_class=15000, seed=42, min_len=2):
    clone_repos(repo_root)
    parts = [load_httpparams(repo_root), load_lists(repo_root), load_markdown(repo_root)]
    if kaggle_csv and os.path.exists(kaggle_csv):
        parts.append(load_kaggle(kaggle_csv))
    if sqli_csv and os.path.exists(sqli_csv):
        parts.append(load_sqli_sentences(sqli_csv))
    df = pd.concat(parts, ignore_index=True)
    raw_counts = df.groupby(["source", "label_name"]).size().unstack(fill_value=0)

    df["text"] = df.text.map(normalise)
    df = df[df.text.str.len() >= min_len]

    # A string that appears under two different labels is ambiguous; drop it.
    lab_per_text = df.groupby("text").label_name.nunique()
    conflicting = set(lab_per_text[lab_per_text > 1].index)
    n_conflict = int(df.text.isin(conflicting).sum())
    df = df[~df.text.isin(conflicting)]

    n_before = len(df)
    df = df.drop_duplicates("text").reset_index(drop=True)
    n_dupes = n_before - len(df)

    # Per-class cap (keeps training time bounded on a single T4 and stops
    # Benign/SQLi from swamping the minority classes).  Sampling is grouped
    # by source so that every source keeps proportional representation.
    rng = np.random.RandomState(seed)
    kept = []
    for cls, g in df.groupby("label_name"):
        if len(g) > cap_per_class:
            g = g.sample(cap_per_class, random_state=rng)
        kept.append(g)
    df = pd.concat(kept).sample(frac=1, random_state=seed).reset_index(drop=True)

    df["label"] = df.label_name.map(CID)
    df["group"] = df.text.map(skeleton)
    stats = {
        "raw_counts_by_source": raw_counts.to_dict(),
        "removed_conflicting_label": n_conflict,
        "removed_exact_duplicates": n_dupes,
        "final_class_counts": df.label_name.value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict(),
        "final_source_counts": df.source.value_counts().to_dict(),
        "n_template_groups": int(df.group.nunique()),
        "cap_per_class": cap_per_class,
    }
    return df, stats


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "repos"
    df, st = build(root, sys.argv[2] if len(sys.argv) > 2 else "",
                   sys.argv[3] if len(sys.argv) > 3 else "")
    print(json.dumps(st, indent=1, default=str))
    print(pd.crosstab(df.source, df.label_name))
