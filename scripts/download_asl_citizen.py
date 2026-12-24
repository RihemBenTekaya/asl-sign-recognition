"""Télécharge, depuis le dataset public ASL Citizen (Microsoft Research), uniquement
les vidéos des signes du vocabulaire, sans télécharger l'archive complète (42.8 Go).

Principe : l'archive ZIP est lue à distance par « requêtes partielles » HTTP
(Range). On lit d'abord le sommaire du ZIP (quelques Mo), puis on ne récupère
que les fichiers voulus (environ 0,5 Mo par vidéo).

Étape 1 — vérification (rapide, ~10-20 Mo) ::

    python scripts/download_asl_citizen.py --check

  -> écrit data/asl_citizen/report.txt : gloses trouvées pour chaque signe,
     nombre de vidéos et de signeurs.

Étape 2 — téléchargement ::

    python scripts/download_asl_citizen.py

  -> data/videos/<participant>/<signe>/<video>.mp4
     data/asl_citizen/manifest.csv  (traçabilité : source, signeur, glose, split officiel)

Classe « nothing » : vidéos d'AUTRES signes du dataset (hors vocabulaire),
pour apprendre au modèle à rejeter les gestes inconnus.

Ensuite : python scripts/extract_from_videos.py

Licence : Microsoft Research License (usage de recherche, non commercial).
Citer : Desai et al., « ASL Citizen: A Community-Sourced Dataset for Advancing
Isolated Sign Language Recognition », NeurIPS 2023 Datasets & Benchmarks.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"

# Gloses candidates dans ASL Citizen pour chaque signe du vocabulaire (ordre de préférence).
ALIASES = {
    "hello": ["HELLO", "HI"],
    "thank_you": ["THANKYOU", "THANKS", "THANK"],
    "please": ["PLEASE"],
    "yes": ["YES"],
    "no": ["NO"],
    "help": ["HELP"],
    "sorry": ["SORRY"],
    "eat": ["EAT", "FOOD", "EATFOOD", "FOODEAT"],
    "drink": ["DRINK"],
    "more": ["MORE"],
    "me": ["ME", "I", "IME", "MEI"],
    "you": ["YOU"],
}


# --------------------------------------------------------------------------- HTTP
class RangeReader:
    """Lecture d'un fichier distant par plages d'octets (HTTP Range)."""

    def __init__(self, url: str, retries: int = 4):
        self.url, self.retries = url, retries
        self.size = self._probe_size()

    def _request(self, start: int, end: int) -> bytes:
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={
                    "Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0 (asl-sign-recognition)"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise RuntimeError(
                            "Le serveur ne permet pas le téléchargement partiel (HTTP %d)." % r.status)
                    data = r.read()
                if len(data) != end - start + 1:
                    raise IOError(f"réponse tronquée ({len(data)}/{end - start + 1} octets)")
                return data
            except RuntimeError:
                raise
            except Exception as exc:  # réseau instable : on réessaie
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise IOError(f"Échec du téléchargement après {self.retries} essais : {last}")

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                cr = r.headers.get("Content-Range", "")
                if r.status != 206 or "/" not in cr:
                    raise SystemExit("Le serveur ne permet pas le téléchargement partiel : "
                                     "il faudrait télécharger l'archive complète.")
                return int(cr.rsplit("/", 1)[1])
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"Lien invalide ou expiré (HTTP {exc.code}). Recopiez le lien de téléchargement.")

    def read(self, start: int, length: int) -> bytes:
        return self._request(start, start + length - 1) if length > 0 else b""


class RemoteFile(io.RawIOBase):
    """Objet fichier « seekable » au-dessus de RangeReader, pour zipfile.ZipFile."""

    def __init__(self, reader: RangeReader):
        self.r, self.pos = reader, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.r.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.r.size - self.pos
        n = min(n, self.r.size - self.pos)
        data = self.r.read(self.pos, n)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def fetch_member(reader: RangeReader, info: zipfile.ZipInfo) -> bytes:
    """Récupère un fichier de l'archive en une seule requête."""
    name_len = len(info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437"))
    blob = reader.read(info.header_offset, 30 + name_len + 1024 + info.compress_size)
    sig, = struct.unpack("<I", blob[:4])
    if sig != 0x04034B50:
        raise IOError(f"en-tête local invalide pour {info.filename}")
    n, m = struct.unpack("<HH", blob[26:30])
    start = 30 + n + m
    if start + info.compress_size > len(blob):  # champ extra inhabituellement long
        blob = reader.read(info.header_offset, start + info.compress_size)
    data = blob[start: start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        out = data
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        out = zlib.decompress(data, -15)
    else:
        raise IOError(f"compression non gérée ({info.compress_type}) pour {info.filename}")
    if zlib.crc32(out) & 0xFFFFFFFF != info.CRC:
        raise IOError(f"somme de contrôle incorrecte pour {info.filename}")
    return out


# ------------------------------------------------------------------- annotations
def norm(g: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", g.upper())


def base_gloss(g: str) -> str:
    """HELLO1 -> HELLO (variantes numérotées)."""
    return re.sub(r"\d+$", "", norm(g))


def _col(header: list[str], *keys: str) -> str | None:
    for h in header:
        hl = h.lower().replace(" ", "").replace("_", "")
        if any(k in hl for k in keys):
            return h
    return None


def read_annotations(reader: RangeReader, zf: zipfile.ZipFile) -> list[dict]:
    rows = []
    csvs = [i for i in zf.infolist() if i.filename.lower().endswith(".csv")]
    if not csvs:
        raise SystemExit("Aucun fichier d'annotations (.csv) trouvé dans l'archive.")
    for info in csvs:
        text = fetch_member(reader, info).decode("utf-8-sig", errors="replace")
        rd = csv.DictReader(io.StringIO(text))
        header = rd.fieldnames or []
        c_vid, c_gloss = _col(header, "video", "file"), _col(header, "gloss")
        c_part = _col(header, "participant", "signer", "user")
        if not (c_vid and c_gloss):
            continue
        split = Path(info.filename).stem.lower()
        for r in rd:
            rows.append({"video": Path(r[c_vid].replace("\\", "/")).name, "gloss": r[c_gloss].strip(),
                         "participant": (r.get(c_part) or "inconnu").strip() if c_part else "inconnu",
                         "split": split})
    if not rows:
        raise SystemExit("Colonnes « video » / « gloss » introuvables dans les CSV : " + ", ".join(i.filename for i in csvs))
    return rows


def match_glosses(rows: list[dict], signs: list[str], overrides: dict[str, str]) -> dict[str, list[str]]:
    """signe -> liste des gloses du dataset retenues."""
    all_glosses = Counter(r["gloss"] for r in rows)
    by_base = defaultdict(list)
    for g in all_glosses:
        by_base[base_gloss(g)].append(g)
    mapping = {}
    for s in signs:
        if s == "nothing":
            continue
        if s in overrides:
            wanted = [norm(x) for x in overrides[s].split("|")]
            mapping[s] = [g for g in all_glosses if norm(g) in wanted or base_gloss(g) in wanted]
            continue
        found = []
        for cand in ALIASES.get(s, [norm(s)]):
            variants = by_base.get(cand, [])
            if variants:
                # une seule variante : on évite de mélanger deux gestes différents
                exact = [g for g in variants if norm(g) == cand]
                found = exact[:1] or [max(variants, key=lambda g: all_glosses[g])]
                break
        mapping[s] = found
    return mapping


def variants_of(rows: list[dict], gloss: str) -> list[str]:
    b = base_gloss(gloss)
    return sorted({r["gloss"] for r in rows if base_gloss(r["gloss"]) == b and r["gloss"] != gloss})


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_") or "x"


# ------------------------------------------------------------------------- main
def main():
    from slr.config import load_config, resolve

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--check", action="store_true", help="vérifier les gloses sans télécharger les vidéos")
    ap.add_argument("--max-per-sign", type=int, default=0, help="limiter le nb de vidéos par signe (0 = toutes)")
    ap.add_argument("--negatives", type=int, default=200, help="nb de vidéos d'autres signes pour « nothing »")
    ap.add_argument("--map", nargs="*", default=[], metavar="signe=GLOSE",
                    help="forcer une correspondance, ex: me=I  ou  eat=EAT|FOOD")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve("data/asl_citizen")
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_root = resolve(cfg.data.videos_dir)
    overrides = dict(m.split("=", 1) for m in args.map)

    print("Connexion à l'archive ASL Citizen ...")
    reader = RangeReader(args.url)
    print(f"Taille de l'archive : {reader.size / 1e9:.1f} Go (seule une petite partie sera téléchargée)")
    zf = zipfile.ZipFile(RemoteFile(reader))
    members = {Path(i.filename).name: i for i in zf.infolist() if i.filename.lower().endswith((".mp4", ".mov", ".webm"))}
    print(f"{len(members):,} vidéos dans l'archive. Lecture des annotations ...")
    rows = [r for r in read_annotations(reader, zf) if r["video"] in members]
    mapping = match_glosses(rows, cfg.signs, overrides)

    # ----- rapport
    sign_of = {g: s for s, gl in mapping.items() for g in gl}
    per_sign = defaultdict(list)
    for r in rows:
        if r["gloss"] in sign_of:
            per_sign[sign_of[r["gloss"]]].append(r)
    lines = [f"Archive : {args.url}", f"Vidéos annotées : {len(rows):,} | gloses : {len(set(r['gloss'] for r in rows)):,}", ""]
    missing = []
    for s, gl in mapping.items():
        vids = per_sign[s]
        n_part = len({v["participant"] for v in vids})
        status = "OK " if vids else "ABSENT"
        lines.append(f"[{status}] {s:10s} <- {', '.join(gl) or '-':25s} {len(vids):4d} vidéos, {n_part:3d} signeurs")
        other = sorted({v for g in gl for v in variants_of(rows, g)})
        if other:
            lines.append(f"         autres variantes disponibles : {', '.join(other)}")
        if not vids:
            missing.append(s)
            near = sorted({r['gloss'] for r in rows if norm(s)[:3] in norm(r['gloss'])})[:15]
            lines.append(f"         gloses proches : {', '.join(near) or '-'}")
    lines.append("")
    lines.append("Pour forcer une glose : --map signe=GLOSE   (ex. --map me=I)")
    report = "\n".join(lines)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    (out_dir / "mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print("\n" + report)
    if args.check:
        print(f"\nRapport -> {out_dir / 'report.txt'}")
        return
    if missing:
        print(f"\n/!\\ Signes sans vidéo : {missing} — ils ne seront pas téléchargés.")

    # ----- sélection
    rng = random.Random(args.seed)
    todo = []
    for s, vids in per_sign.items():
        vids = sorted(vids, key=lambda r: r["video"])
        if args.max_per_sign:
            rng.shuffle(vids)
            vids = vids[: args.max_per_sign]
        todo += [(s, r) for r in vids]
    if "nothing" in cfg.signs and args.negatives > 0:
        vocab_bases = {base_gloss(g) for gl in mapping.values() for g in gl}
        others = [r for r in rows if base_gloss(r["gloss"]) not in vocab_bases]
        rng.shuffle(others)
        # au plus 1 vidéo par glose pour couvrir un maximum de gestes différents
        seen, neg = set(), []
        for r in others:
            if r["gloss"] not in seen:
                seen.add(r["gloss"])
                neg.append(r)
            if len(neg) >= args.negatives:
                break
        todo += [("nothing", r) for r in neg]

    def target(sign, r):
        return videos_root / f"asl_{safe(r['participant'])}" / sign / r["video"]

    pending = [(s, r) for s, r in todo if not target(s, r).exists()]
    total_mb = sum(members[r["video"]].compress_size for _, r in pending) / 1e6
    print(f"\nÀ télécharger : {len(pending)} vidéos (~{total_mb:.0f} Mo) ; déjà présentes : {len(todo) - len(pending)}")

    def job(item):
        s, r = item
        data = fetch_member(reader, members[r["video"]])
        dst = target(s, r)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return len(data)

    done, errors, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(job, it): it for it in pending}
        for fut in as_completed(futures):
            try:
                fut.result()
                done += 1
            except Exception as exc:
                errors += 1
                print(f"  [erreur] {futures[fut][1]['video']} : {exc}")
            if done % 20 == 0 or done == len(pending):
                el = time.time() - t0
                print(f"  {done}/{len(pending)} vidéos ({el:.0f} s)")

    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["signe", "glose_asl_citizen", "participant", "split_officiel", "video", "chemin"])
        for s, r in todo:
            w.writerow([s, r["gloss"], r["participant"], r["split"], r["video"],
                        target(s, r).relative_to(ROOT).as_posix()])
    print(f"\nTerminé : {done} téléchargées, {errors} erreurs. Manifeste -> {out_dir / 'manifest.csv'}")
    print("Étape suivante : python scripts/extract_from_videos.py")
    if errors:
        print("Relancez la même commande pour réessayer les vidéos en erreur (les autres sont conservées).")


if __name__ == "__main__":
    main()
