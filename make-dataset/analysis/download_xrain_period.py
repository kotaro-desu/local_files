#!/usr/bin/env python3
"""Download XRAIN archives for specified periods and targets.

This utility automates the workflow of the legacy scripts found under
``xrain/xrain-download-script-3`` by combining listing and download steps in a
single command-line tool.  It supports the composite, composite_cx, raw, and
intermediated datasets published via the DIAS XRAIN portal.

Example
-------

    python3 analysis/download_xrain_period.py \
        --start 2025-09-11T00:00 --end 2025-10-20T23:59 \
        --targets composite_cx/HOKAIDO,composite_cx/KANTO \
        --output-root xrain_data

Credentials can be supplied via ``--user``/``--password`` options or a netrc
file (see ``--help``).  When neither is provided, the script will interactively
prompt for them.
"""

from __future__ import annotations

import argparse
import dataclasses
import getpass
import html.parser
import http.client
import netrc
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple


XRRAIN_HOST = "xrain.diasjp.net"
SEARCH_URL = f"http://{XRRAIN_HOST}/original/search.cgi"
DOWNLOAD_URL = f"http://{XRRAIN_HOST}/original/download.cgi"


class LoginError(RuntimeError):
    """Raised when CAS authentication fails."""


class CASLoginParser(html.parser.HTMLParser):
    """Minimal parser to extract CAS login form parameters."""

    def __init__(self) -> None:  # pragma: no cover - thin wrapper
        super().__init__()
        self.action: Optional[str] = None
        self.data: dict[str, str] = {}

    def handle_starttag(self, tagname: str, attributes: Sequence[Tuple[str, str]]) -> None:
        if tagname.lower() == "form":
            attr = dict(attributes)
            if "action" in attr:
                self.action = attr["action"]
        elif tagname.lower() == "input":
            attr = dict(attributes)
            if "name" in attr and "value" in attr:
                self.data[attr["name"]] = attr["value"]


class DIASAccess:
    """Session helper that mirrors the legacy downloader behaviour."""

    def __init__(self, username: str, password: str) -> None:
        import http.cookiejar

        self._cas_url = "https://auth.diasjp.net/cas/login?"
        self._username = username
        self._password = password
        cookie_jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))

    def open(self, url: str, data: Optional[str] = None) -> urllib.response.addinfourl:
        payload = data.encode("utf-8") if data is not None else None
        response = self._opener.open(url, payload)
        redirected_url = response.geturl()

        if redirected_url != url and redirected_url.startswith(self._cas_url):
            response = self._login_cas(response)
            if payload is not None:
                response.close()
                response = self._opener.open(url, payload)
        return response

    def _login_cas(self, response: urllib.response.addinfourl) -> urllib.response.addinfourl:
        parser = CASLoginParser()
        parser.feed(response.read().decode("utf-8"))
        parser.close()

        if parser.action is None:
            raise LoginError("Unexpected login page structure")

        action_url = urllib.parse.urljoin(response.geturl(), parser.action)
        form_data = parser.data
        form_data["username"] = self._username
        form_data["password"] = self._password

        response.close()
        encoded = urllib.parse.urlencode(form_data).encode("utf-8")
        response = self._opener.open(action_url, encoded)

        if response.geturl() == action_url:
            raise LoginError("Authentication failed; check credentials")
        return response


# Legacy dictionaries copied from the 2018 scripts; kept intact for compatibility.
AREA = {
    "TOUKYOU": "TOUKYOU001",
    "HOKURIKU": "HOKURIKU01",
    "NAGOYA": "NAGOYA0001",
    "KINKI": "KINKI00001",
    "KURIKOMA": "KURIKOMA01",
    "SHIZUOKA": "SHIZUOKA01",
    "OKAYAMA": "OKAYAMA001",
    "HIROSHIMA": "HIROSHIMA1",
    "FUKUOKA": "FUKUOKA001",
    "OOSUMI": "OOSUMI0001",
    "NIIGATA": "NIIGATA001",
    "SAPPORO": "SAPPORO001",
    "FUKUSHIMA": "FUKUSHIMA1",
    "KUMAMOTO": "KUMAMOTO01",
}

SITE = {
    "KANTOU": "TOUKYOU001/KANTOU0000",
    "SHINYOKO": "TOUKYOU001/SHINYOKO00",
    "YATTAJIMA": "TOUKYOU001/YATTAJIMA0",
    "UJIIE": "TOUKYOU001/UJIIE00000",
    "FUNABASHI": "TOUKYOU001/FUNABASHI0",
    "MIZUHASHI": "HOKURIKU01/MIZUHASHI0",
    "NOUMI": "HOKURIKU01/NOUMI00000",
    "BISAI": "NAGOYA0001/BISAI00000",
    "ANJOU": "NAGOYA0001/ANJOU00000",
    "SUZUKA": "NAGOYA0001/SUZUKA0000",
    "ROKKO": "KINKI00001/ROKKO00000",
    "KATSURAGI": "KINKI00001/KATSURAGI0",
    "JUUBUSAN": "KINKI00001/JUUBUSAN00",
    "TANOKUCHI": "KINKI00001/TANOKUCHI0",
    "WAKUYA": "KURIKOMA01/WAKUYA0000",
    "IWANUMA": "KURIKOMA01/IWANUMA000",
    "MORIOKA": "KURIKOMA01/MORIOKA000",
    "TAKANOSU": "KURIKOMA01/TAKANOSU00",
    "ICHINOSEKI": "KURIKOMA01/ICHINOSEKI",
    "ICHIHASAMA": "KURIKOMA01/ICHIHASAMA",
    "SHIZUKITA": "SHIZUOKA01/SHIZUKITA0",
    "KANUKI": "SHIZUOKA01/KANUKI0000",
    "FUJINOMIYA": "SHIZUOKA01/FUJINOMIYA",
    "HAMAMATSU": "SHIZUOKA01/HAMAMATSU0",
    "KUMAYAMA": "OKAYAMA001/KUMAYAMA00",
    "TSUNEYAMA": "OKAYAMA001/TSUNEYAMA0",
    "NOGAIBARA": "HIROSHIMA1/NOGAIBARA0",
    "USHIO": "HIROSHIMA1/USHIO00000",
    "KUSENBU": "FUKUOKA001/KUSENBU000",
    "SUGADAKE": "FUKUOKA001/SUGADAKE00",
    "FURUTSUKI": "FUKUOKA001/FURUTSUKI0",
    "KAZASI": "FUKUOKA001/KAZASI0000",
    "SAKURAJIMA": "OOSUMI0001/SAKURAJIMA",
    "KYOUGASE": "NIIGATA001/KYOUGASE00",
    "NAKANOKUTI": "NIIGATA001/NAKANOKUTI",
    "KITAHIRO": "SAPPORO001/KITAHIRO00",
    "ISHIKARI": "SAPPORO001/ISHIKARI00",
    "DATE": "FUKUSHIMA1/DATE000000",
    "TAMURA": "FUKUSHIMA1/TAMURA0000",
    "YAMAGA": "KUMAMOTO01/YAMAGA0000",
    "UKI": "KUMAMOTO01/UKI0000000",
}

AREA_CX = {
    "HOKAIDO": "HOKAIDO001",
    "TOHOKU": "TOHOKU0001",
    "KANTO": "KANTO00001",
    "CYUGOKU": "CYUGOKU001",
    "KYUSYU": "KYUSYU0001",
    "OKINAWA": "OKINAWA001",
}


TARGETS = {
    "composite": {"root": "composite/", "lookup": AREA},
    "composite_cx": {"root": "composite_cx/", "lookup": AREA_CX},
    "raw": {"root": "kyoku1/", "lookup": SITE},
    "intermediated": {"root": "kyoku2/", "lookup": SITE},
}


@dataclasses.dataclass
class TargetSpec:
    dataset: str
    area: str
    code: str
    storage_dir: Path


def chunked(iterable: Sequence[str], size: int) -> Iterator[List[str]]:
    for pos in range(0, len(iterable), size):
        yield list(iterable[pos : pos + size])


def resolve_targets(raw_targets: Sequence[str], output_root: Path) -> List[TargetSpec]:
    specs: List[TargetSpec] = []
    for token in raw_targets:
        token = token.strip()
        if not token:
            continue
        try:
            dataset, location = token.split("/", 1)
        except ValueError as exc:
            raise ValueError(f"Invalid target format '{token}'. Expected dataset/location.") from exc

        if dataset not in TARGETS:
            raise ValueError(f"Unknown dataset '{dataset}' in target '{token}'.")

        lookup = TARGETS[dataset]["lookup"]
        if location not in lookup:
            raise ValueError(f"Unknown location '{location}' for dataset '{dataset}'.")

        code = lookup[location]
        root = TARGETS[dataset]["root"].rstrip("/")
        storage_dir = output_root / f"{root}_{location}"
        specs.append(TargetSpec(dataset=dataset, area=location, code=code, storage_dir=storage_dir))
    if not specs:
        raise ValueError("No valid targets resolved")
    return specs


def build_list_params(spec: TargetSpec, start: str, end: str, elevations: Sequence[str]) -> List[str]:
    params = [f"start={start}:00", f"end={end}:00"]
    for el in elevations:
        params.append(f"elevation[]={el}")
    root = TARGETS[spec.dataset]["root"]
    params.append(f"data[]={root}{spec.code}")
    return params


def fetch_file_ids(client: DIASAccess, params: Sequence[str]) -> List[str]:
    payload = "&".join(params)
    with client.open(SEARCH_URL, payload) as response:
        body = response.read()
    root = ET.fromstring(body)
    return [item.attrib["id"] for item in root.findall("item")]


def download_tar(client: DIASAccess, file_ids: Sequence[str], output_file: Path, retries: int = 3) -> None:
    params = ["archiver=tar"] + [f"file={fid}" for fid in file_ids]
    payload = "&".join(params)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            with client.open(DOWNLOAD_URL, payload) as response, output_file.open("wb") as fh:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
            return
        except (http.client.IncompleteRead, urllib.error.URLError) as exc:
            last_error = exc
            try:
                output_file.unlink()
            except FileNotFoundError:
                pass
            if attempt < retries:
                backoff = 2 ** (attempt - 1)
                print(f"  [WARN] Download interrupted (attempt {attempt}/{retries}); retrying in {backoff}s...")
                time.sleep(backoff)
                continue
            raise
    if last_error:
        raise last_error


def download_chunk_worker(args: Tuple[str, str, TargetSpec, int, List[str], Path]) -> Tuple[bool, str]:
    """Worker function for parallel downloads. Returns (success, message)."""
    username, password, spec, index, chunk_ids, output_name = args
    
    if output_name.exists() and output_name.stat().st_size > 0:
        return True, f"[SKIP] {spec.dataset}/{spec.area} -> {output_name.name} (already present)"
    
    try:
        client = DIASAccess(username, password)
        download_tar(client, chunk_ids, output_name)
        return True, f"[OK] {spec.dataset}/{spec.area} -> {output_name.name} ({len(chunk_ids)} files)"
    except (LoginError, urllib.error.URLError) as exc:
        return False, f"[ERROR] Failed to download chunk {index} for {spec.dataset}/{spec.area}: {exc}"


def resolve_credentials(netrc_path: Optional[Path], user: Optional[str], password: Optional[str]) -> Tuple[str, str]:
    login = user
    secret = password

    if netrc_path is not None:
        try:
            auth = netrc.netrc(netrc_path).authenticators(XRRAIN_HOST)
            if auth:
                login = login or auth[0]
                secret = secret or auth[2]
        except FileNotFoundError:
            raise FileNotFoundError(f"Specified netrc file not found: {netrc_path}")

    if login is None:
        login = input("DIAS username: ")
    if secret is None:
        secret = getpass.getpass("DIAS password: ")
    return login, secret


def download_target_worker(
    spec: TargetSpec,
    file_ids: List[str],
    chunk_size: int,
    username: str,
    password: str,
) -> Tuple[str, int, int]:
    """Worker function to download all chunks for a single target (region)."""
    client = DIASAccess(username, password)
    success_count = 0
    skip_count = 0
    
    for index, chunk_ids in enumerate(chunked(file_ids, chunk_size)):
        output_name = spec.storage_dir / f"data_part_{index:05d}.tar"
        if output_name.exists() and output_name.stat().st_size > 0:
            skip_count += 1
            continue
        try:
            download_tar(client, chunk_ids, output_name)
            success_count += 1
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to download chunk {index} for {spec.dataset}/{spec.area}: {exc}"
            )
    
    return f"{spec.dataset}/{spec.area}", success_count, skip_count


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    default_targets = ",".join(
        [
            "composite_cx/HOKAIDO",
            "composite_cx/TOHOKU",
            "composite_cx/KANTO",
            "composite_cx/CYUGOKU",
            "composite_cx/KYUSYU",
            "composite_cx/OKINAWA",
        ]
    )

    parser = argparse.ArgumentParser(
        description="Download XRAIN composite archives using DIAS authentication",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Targets should follow the format dataset/location (e.g. composite_cx/KANTO).
            Multiple targets can be separated by commas.  Credentials are sourced from
            the specified netrc file, the --user/--password options, or prompted
            interactively when omitted.
            """
        ),
    )
    parser.add_argument("--start", required=True, help="Period start in YYYY-MM-DDThh:mm")
    parser.add_argument("--end", required=True, help="Period end in YYYY-MM-DDThh:mm")
    parser.add_argument(
        "--targets",
        default=default_targets,
        help="Comma-separated list of dataset/location pairs to download",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("xrain_data"),
        help="Directory where dataset subfolders will be created",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Number of files to bundle into a single tar download",
    )
    parser.add_argument("--netrc", type=Path, help="Optional path to a netrc file")
    parser.add_argument("--user", help="DIAS username; overrides netrc entry")
    parser.add_argument("--password", help="DIAS password; overrides netrc entry")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching files without downloading",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel download workers (default: 1 for sequential)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)

    try:
        targets = resolve_targets(args.targets.split(","), args.output_root)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    elevations = [f"EL{i:02d}0000" for i in range(13)]

    try:
        username, password = resolve_credentials(args.netrc, args.user, args.password)
        client = DIASAccess(username, password)
    except (LoginError, FileNotFoundError) as exc:
        print(f"[ERROR] Credential error: {exc}", file=sys.stderr)
        return 1

    total_files = 0
    per_target: List[tuple[TargetSpec, List[str]]] = []

    for spec in targets:
        try:
            params = build_list_params(spec, args.start, args.end, elevations)
            file_ids = fetch_file_ids(client, params)
        except (LoginError, urllib.error.URLError, ET.ParseError) as exc:
            print(f"[ERROR] Failed to query DIAS for {spec.dataset}/{spec.area}: {exc}", file=sys.stderr)
            return 1
        spec.storage_dir.mkdir(parents=True, exist_ok=True)
        per_target.append((spec, file_ids))
        total_files += len(file_ids)
        print(f"{spec.dataset}/{spec.area}: {len(file_ids)} file(s) matched")

    if total_files == 0:
        print("No files matched the given criteria.")
        return 0

    if args.dry_run:
        for spec, file_ids in per_target:
            for fid in file_ids:
                print(f"{spec.dataset}/{spec.area}: {fid}")
        return 0

    chunk_size = max(1, args.chunk_size)
    print(f"Starting downloads into {args.output_root} (chunk size={chunk_size}, workers={args.workers})...")

    if args.workers > 1:
        # Parallel download with ProcessPoolExecutor
        tasks = []
        for spec, file_ids in per_target:
            if not file_ids:
                continue
            for index, chunk_ids in enumerate(chunked(file_ids, chunk_size)):
                output_name = spec.storage_dir / f"data_part_{index:05d}.tar"
                tasks.append((username, password, spec, index, chunk_ids, output_name))
        
        if not tasks:
            print("No files to download.")
            return 0
        
        failed = False
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(download_chunk_worker, task): task for task in tasks}
            for future in as_completed(futures):
                success, message = future.result()
                print(message)
                if not success:
                    failed = True
        
        if failed:
            print("[ERROR] Some downloads failed.", file=sys.stderr)
            return 1
    else:
        # Sequential download (original behavior)
        for spec, file_ids in per_target:
            if not file_ids:
                continue
            for index, chunk_ids in enumerate(chunked(file_ids, chunk_size)):
                output_name = spec.storage_dir / f"data_part_{index:05d}.tar"
                if output_name.exists() and output_name.stat().st_size > 0:
                    print(f"[SKIP] {spec.dataset}/{spec.area} -> {output_name} (already present)")
                    continue
                try:
                    download_tar(client, chunk_ids, output_name)
                    print(f"[OK] {spec.dataset}/{spec.area} -> {output_name} ({len(chunk_ids)} files)")
                except urllib.error.URLError as exc:
                    print(
                        f"[ERROR] Failed to download chunk {index} for {spec.dataset}/{spec.area}: {exc}",
                        file=sys.stderr,
                    )
                    return 1

    print("Download complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
