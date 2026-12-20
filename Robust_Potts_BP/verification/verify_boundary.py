"""Appendices U and V. Only NumPy, Python and the grid C++17 helper."""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic
from fractions import Fraction as Q
import numpy as np
from boundary import tables, triple, radial, initial, bulk

root=Path(__file__).resolve().parent/'boundary'
def interpolation():
    assert tables.DEG==18 and tables.START==106
    assert tables.KNOTS[0]==0 and tables.KNOTS[1]==Q(1,2) and tables.KNOTS[-1]==128
    assert all(a<b for a,b in zip(tables.KNOTS,tables.KNOTS[1:]))
    assert len(tables.KNOTS)==18
    N=tables.nodes.NODES[18]
    assert max(sum(map(abs,row)) for row in tables.trans())<187418
    assert max(abs(z)/128**19 for a,b in zip(N,N[1:])
               for z in tables.nodes.polynomial(a,b,N))<tables.P==Q(16,10**12)
    assert tables.check()<Q(55,10**15)
    # Regular panels, including a truncation allowance and the integer transform.
    r=187418
    assert Q(26*55+100,10**15)+Q(30000*r**3+100*(r*r+r+1),2**106)+Q(1,10**13)<Q(5,10**12)
    # Radial panels
    assert 13*tables.P*Q(1,4)**19*10**7<Q(1,10**14)
    assert Q(10**7*171**6*r**3,2**220)+Q(10**6*(r*r+r+1),2**170)<Q(1,10**20)
    triple.check()

def weights(rows):
    return np.ascontiguousarray(np.asarray(rows,dtype=np.float64).T*
                  np.r_[np.ones(15),np.full(15,9.),1.][:,None])
def audit(A,X,eps,kind):
    assert np.isfinite(A).all() and A.dtype==np.float64 and np.max(abs(A))<=4.
    cost=abs(X).sum(0)
    assert np.isfinite(X).all() and (cost>1.e-10).all() and (cost<1.e9).all()
    for i in range(0,len(A),8192):
        B=A[i:i+8192]@X
        ok=B>eps*cost
        if not ok.all():
            x,y=np.argwhere(~ok)[0]
            raise ArithmeticError('support',kind,i+x,y,B[x,y],cost[y])
def regular(rows,exe,show=True):
    X=weights(np.vstack([rows[j] for j in (0,2,4,6)]))
    count=0;start=monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'constants'
        tables.write(file)
        with subprocess.Popen([str(exe),str(file)],stdout=subprocess.PIPE) as p:
            try:
                for i in range(1,17**3,4):
                    k=min(17**3-i,4)
                    block=p.stdout.read(k*19**3*31*8)
                    A=np.frombuffer(block,dtype='<f8').reshape(k*19**3,31)
                    audit(A,X,5.e-12,('regular',i))
                    count+=len(A)
                    if show and ((i-1)%800==0 or i+k==17**3):
                        print('Regular controls',count,'seconds',round(monotonic()-start,1),flush=True)
                assert not p.stdout.read(1)
                assert p.wait()==0
            finally:
                if p.poll() is None:p.kill()
    assert count==(17**3-1)*19**3
    return count
def angular(rows):
    count=0
    for loc,A in radial.tiles():
        for order in (0,2,4,6):
            if loc[0] or not order:B=A[:,:31]
            else:
                i=31+30*(order//2-1)
                B=np.c_[A[:,i:i+30],np.zeros(len(A))]
            audit(B,weights(rows[order]),2.e-13,('radial',loc,order))
        count+=len(A)
    assert count==6*19**3
    print('Radial controls',count,flush=True)
    return count
def scalar(path):
    interpolation()
    with np.load(path,allow_pickle=False) as f:
        rows,bounds=initial.check(f)
        rows[0]=bulk.check(f,bounds)
    print('Orders and numbers of supports',[(k,len(rows[k])) for k in sorted(rows)],flush=True)
    return rows
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--binary',default=str(root/'grid'))
    args=a.parse_args()
    if not __debug__ or sys.byteorder!='little' or sys.float_info.mant_dig!=53:
        raise RuntimeError('use normal Python with little-endian binary64')
    start=monotonic()
    rows=scalar(root/'proof.npz')
    count=angular(rows)
    count+=regular(rows,Path(args.binary).resolve())
    print('Four-coloring passed',count,'controls in',round(monotonic()-start,1),'seconds',flush=True)
if __name__=='__main__':main()
