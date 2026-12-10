#!/usr/bin/env python3
"""Fetch the private, versioned course artifact before a reproducible cloud build."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]

def install_archive(archive,root,metadata):
    archive=Path(archive)
    root=Path(root).resolve()
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=metadata['sha256']:
        raise ValueError('Course artifact checksum does not match the configured version.')
    with tarfile.open(archive,'r:gz') as bundle:
        members=bundle.getmembers()
        for member in members:
            target=(root/member.name).resolve()
            if not target.is_relative_to(root/'corpus') or member.issym() or member.islnk() or not (member.isdir() or member.isfile()):
                raise ValueError('Course artifact contains an invalid source path.')
        bundle.extractall(root,members=members,filter='data')
    manifest=json.loads((root/'corpus'/'manifest.json').read_text())
    if manifest['corpus_version']!=metadata['corpus_version']:
        raise ValueError('Course artifact version does not match the build configuration.')
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    metadata=json.loads((ROOT/'corpus'/'artifact.json').read_text())
    with tempfile.TemporaryDirectory() as directory:
        archive=args.archive or Path(directory)/'course-corpus.tar.gz'
        if args.archive is None:
            subprocess.run(['gcloud','storage','cp',metadata['uri'],str(archive)],check=True)
        manifest=install_archive(archive,ROOT,metadata)
        print(f"Prepared {manifest['total_documents']} documents, {manifest['total_pages']} pages, corpus {manifest['corpus_version']}.")

if __name__=='__main__': main()
