"""Fetch hash-locked build-only wheels; runtime always operates offline."""
import argparse
import subprocess

BASE='/opt/sglang/bin/python3'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('wheels',));p.parse_args()
    for lock,folder in [('/build-locks/requirements-missing-ui.lock','/ui-wheels'),('/opt/workshop-env/requirements.lock','/transfer-wheelhouse')]:
        subprocess.run([BASE,'-m','pip','download','--no-deps','--only-binary=:all:','--require-hashes',
            '--dest',folder,'--requirement',lock],check=True)

if __name__=='__main__':main()
