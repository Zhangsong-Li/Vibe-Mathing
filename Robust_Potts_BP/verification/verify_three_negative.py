"""Reconstruct and check the certificates for all negative three-color channels.

No solver is used here. See Appendix K for the analytic argument, compiler
requirements and an explanation of the temporary storage. By default all
sectors and all the field and scalar comparisons are run.
"""
import argparse
from fractions import Fraction as Q
import lzma
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from coloring.weights import loadrows
from disassortative import charts as chart, tube, dual, bounds
import verify_curvature

HERE=Path(__file__).resolve().parent
SRC=HERE/'disassortative'
CERT=SRC/'cert'
PROGRAMS=('makegrid','faces','normals','compare')

def curvature():
    old=verify_curvature.STRIPS
    try:
        verify_curvature.STRIPS=[(Q(0),Q(1,2),Q(401,100))]
        return verify_curvature.verify()
    finally:verify_curvature.STRIPS=old

def sectors(folder=CERT,complete=True):
    out={}
    for p in sorted(folder.glob('*.xz')):
        with lzma.open(p,'rb') as f:
            spec,ix,knots,parts=tube.head(f)
        bounds.rules(spec)
        assert ix==sorted(set(ix))
        assert ix[:4]==[0,1,2,3]
        out[p.stem]=(spec,len(ix),len(knots),sum(parts))
    if complete:
        lo=Q(0)
        for (j,a,b),*rest in sorted(out.values(),key=lambda z:z[0][1]):
            assert a==lo and b>a,('gap or overlap',lo,a)
            lo=b
        assert lo==1
        assert {x.stem for x in folder.glob('*.txt')}==set(out)
    return out

def summary(info):
    print('Sectors',len(info),'knots',sum(r for s,n,r,t in info.values()),
        'segments',sum(t for s,n,r,t in info.values()),'static rows',sum(2*n*r for s,n,r,t in info.values()),
        'faces',sum(2*n*t for s,n,r,t in info.values()),flush=True)

def run(program,*args):
    subprocess.run([SRC/program,*args],check=True)

def grid(root,name,plus,intervals,angular,matrix=False):
    temp=root/'grid.input'
    chart.data(temp,plus,intervals,angular,matrix)
    path=root/name
    run('makegrid',temp,path)
    cols=55 if plus else 92
    count=(len(angular)-1)*chart.SIZE**2
    if matrix:
        count*=3*(cols*len(intervals)+(55 if intervals[0][-1]==1 else 0))
    else:count*=55*len(intervals)
    assert path.stat().st_size==8*count
    return path

def radial(spec):
    j,l,h=spec
    out=[chart.trih(i,l,h)[0] for i in range(j)]
    if l:out.append(chart.tay(l,h,j))
    return out

def scalar(root,spec,face,base):
    j,l,h=spec
    settings=root/'settings'
    with settings.open('wb') as f:chart.settings(spec,f)
    minus=grid(root,'minus',False,radial(spec),chart.Y)
    tail=[]
    if not l:
        tail=[grid(root,'last',False,list(map(chart.standard,chart.R[j-1:])),chart.Y)]
    run('normals',settings,face,base,minus,*tail)
    for item in [minus,*tail]:item.unlink()

def field(root,spec,ix,data,rows,base,angular):
    j,l,h=spec
    dest=root/'weights'
    with dest.open('wb') as f:
        dual.weights(spec,ix,data,rows,f,extra=j-1,angular=angular)
    ny=dual.sizes(spec,angular)[-1]
    minus=grid(root,'right',False,radial(spec),angular[:ny+1],True)
    tail=[]
    if not l:
        tail=[grid(root,'last',False,list(map(chart.standard,chart.R2[j-1:])),angular,True)]
    run('compare',dest,base,minus,*tail)
    for item in [minus,*tail]:item.unlink()

def verify(root,info,part):
    checks=part in ('all','scalar')
    fields=part in ('all','fields')
    if checks:
        fs=grid(root,'plus',True,list(map(chart.standard,chart.R)),chart.Y)
    if fields:
        fm=grid(root,'left',True,list(map(chart.standard,chart.R2)),chart.Y2,True)
    total=0
    for key,header in sorted(info.items(),key=lambda z:-z[1][0][1]):
        tic=time.monotonic()
        print('Checking',key,header,flush=True)
        face=root/'faces.in'
        spec,ix,h,m,data=tube.read(CERT/(key+'.xz'),face)
        assert (spec,len(ix),len(h),sum(m))==header
        run('faces',face)
        rows=loadrows(CERT/(key+'.txt'))
        total+=len(rows)
        if checks:scalar(root,spec,face,fs)
        if fields:
            field(root,spec,ix,data,rows,fm,chart.Y2)
            if not spec[1]:
                # This is the final sector. Cover the second angular interval.
                extra=grid(root,'more',True,list(map(chart.standard,chart.R2)),chart.Y3,True)
                field(root,spec,ix,data,rows,extra,chart.Y3)
                extra.unlink()
        else:
            with (root/'weights').open('wb') as f:dual.weights(spec,ix,data,rows,f,extra=spec[0]-1)
        print('Passed',key,'bands',len(rows),'in %.1f seconds'%(time.monotonic()-tic),flush=True)
    print('Total bands',total,flush=True)

def main():
    if not __debug__:sys.exit('Python assertions must be enabled.')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=['all','metadata','profiles','scalar','fields'],nargs='?',default='all')
    cli.add_argument('--sectors',nargs='+',help='verify only the named sectors, for example A00')
    cli.add_argument('--workdir',type=Path,help='directory for a fresh temporary subdirectory')
    args=cli.parse_args()
    tic=time.monotonic()
    bounds.verify()
    curvature()
    info=sectors()
    summary(info)
    if args.sectors is not None:info={key:info[key] for key in args.sectors}
    if args.part!='metadata':
        with TemporaryDirectory(dir=args.workdir) as tmp:
            verify(Path(tmp),info,args.part)
    print('Passed',args.part,'for',len(info),'sectors in %.1f seconds'%(time.monotonic()-tic),flush=True)

if __name__=='__main__':main()
