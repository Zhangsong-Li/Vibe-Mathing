"""Verify Appendix J by reconstructing both grids from rational data."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from coloring import bounds, character, nodes, field_nodes, weights

HERE=Path(__file__).resolve().parent
SRC=HERE/'coloring'

def pipe(source,check):
    with subprocess.Popen(source,stdout=subprocess.PIPE) as p:
        try:
            subprocess.run(check,stdin=p.stdout,check=True)
        finally:
            p.stdout.close()
        status=p.wait()
        if status:
            raise subprocess.CalledProcessError(status,source)

def verify(tmp,target):
    bounds.verify()
    data=[]
    def collect(k,j,h0,h1,n,c,d,u,hs,e,ec):
        a=character.Q(h0*n+j*(h1-h0),n*100000000)
        b=character.Q(h0*n+(j+1)*(h1-h0),n*100000000)
        data.append((a,b,c,d,u,e,ec))
    profile=tmp/'profile.bin'
    character.checks(SRC/'profile.xz',profile,collect)
    if target in ('all','scalar'):
        nodes.write_input(tmp/'scalar')
        pipe([SRC/'grid',tmp/'scalar','-'],[SRC/'profile',profile,'-'])
    if target in ('all','fields'):
        rows=weights.loadrows(SRC/'fields.txt')
        weights.export(tmp/'weights',rows,data)
        field_nodes.field_nodes(tmp/'field')
        pipe([SRC/'grid',tmp/'field','-','field'],[SRC/'matrices',tmp/'weights','-'])

if __name__=='__main__':
    if not __debug__:sys.exit('Python assertions must be enabled.')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=['scalar','fields','all'],nargs='?',default='all')
    args=cli.parse_args()
    tic=time.monotonic()
    with TemporaryDirectory() as tmp:
        verify(Path(tmp),args.part)
    print('Three-coloring',args.part,'passed in %.1f seconds'%(time.monotonic()-tic))
