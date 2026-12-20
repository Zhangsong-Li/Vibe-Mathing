"""Exponential representations for q=4.  All integer exponents in 480ths."""
import itertools,math,functools,collections
import numpy as np
UNIT=480
def uniq(ks):
    return tuple(sorted(ks))
def flip(u):
    return tuple((a,-b) for a,b in u)
def compl(u):
    return uniq(u)!=uniq(flip(u))
def powers(st=5):
    U=UNIT
    basic=[(4,4),(2,6),(2,2,4),(8/3,8/3,8/3),(2,2,2,2)]
    def tup(re,im=()):
        return tuple(((160 if x==8/3 else int(U*x/8)),264*(im[j] if j<len(im) else 0)) for j,x in enumerate(re))
    modes=[tup(v) for v in basic]
    modes += [tup(v,(1,-1)) for v in basic[:3]]
    modes += [tup(basic[2],(1,0,-1)),tup(basic[3],(1,-1,0)),tup(basic[4],(1,-1)),tup(basic[4],(1,1,-1,-1))]
    modes += [tup((.25,7.75))]
    if st==5:
        modes+=[tup(v,(2,-2)) for v in basic[:3]]
        modes += [tup(basic[2],(2,0,-2)),tup(basic[4],(2,-2))]
    modes.append(tup((.5,2,5.5)))
    assert all(sum(r for r,j in v)==480 and sum(j for r,j in v)==0 for v in modes)
    return tuple(modes)
def mode_complex(st=5):
    return [tuple(complex(a,b)/UNIT for a,b in row) for row in powers(st)]
def terms(st=5):
    rows=[];ids=[]
    for j,r in enumerate(powers(st)):
        pairs=set()
        for i,k in itertools.combinations(range(len(r)),2):
            s=(r[i],r[k])
            if min(r[i][0],r[k][0])<UNIT//4:continue
            if uniq(s) in pairs or not compl(r) and uniq(flip(s)) in pairs:continue
            pairs.add(uniq(s));rows.append((r,i,k));ids.append(j)
    return rows+[(( (UNIT,0),(0,0)),0,1)],np.array(ids+[len(powers(st))])
def terms_complex(st=5):
    ts,idx=terms(st)
    return [(tuple(complex(a,b)/UNIT for a,b in v),(i,j)) for v,i,j in ts],idx
def imag_marks(st=5):
    return np.flatnonzero([compl(r) for r in powers(st)])
def imag_terms(st=5):
    return np.flatnonzero([compl(r) or compl([r[i],r[k]]) for r,i,k in terms(st)[0]])
PA=tuple(itertools.permutations(range(4)))
IJ=tuple(itertools.combinations_with_replacement(range(3),2))
Z0=(0,0)
def svectors():
    return [tuple(UNIT if i>=j else 0 for j in (1,2,3)) for i in range(4)]
def termdict(st=5,kind=1):
    # writes exponent coefficient list for scalar (kind=0), field (1) or positive error envelope (2)
    if kind:
        ts,ids=terms(st);iq=imag_terms(st)
    else:
        ts=[(r,0,1) for r in powers(st)];iq=imag_marks(st)
    n=len(ts);N=n+len(iq)
    G=collections.defaultdict(lambda:collections.defaultdict(complex))
    shift=UNIT if kind else UNIT-UNIT//32
    # real pair terms L=(1/4) sum_perm f (zi-zj)^2.
    # common denominator 192*UNIT for scalar; field 64*UNIT.
    base=64*UNIT if kind else 192*UNIT
    V=svectors()
    vr=[np.array(a) for a in V]
    e=list(range(4))
    def add(b,scale,j,q=0):
        if not scale:return
        key=tuple(b)
        # accumulate two parts as real-integer
        G[key][(q,j)]+=scale
    p0=np.zeros(3,dtype=complex)+shift
    assert n==len(ts)
    for j,(r,i,k) in enumerate(ts):
        r=r+(Z0,)*(4-len(r))
        if not kind:
            for y in vr:
                add(p0+y,base//4,j)
                add(p0+y,-base//2,j+N)
        if kind and j==n-1:
            # q/2 sum (1+w_i) z_i^2, use unnormalized (wbar+w_i)
            # D=q/2 sum (2*wbar^2/w_i-wbar-w_i) z_i^2
            for q,(a,b) in enumerate(IJ):
                for t in e:
                    if t and (a!=b or a!=t-1):continue
                    z=p0 if t else p0+vr[a+1]+vr[b+1]
                    add(z+vr[t],2*base,j,q)
                    add(z+vr[t],-2*base,j+N,q)
                    for y in vr:
                        add(z+y,base//2,j,q)
                        add(z+y,-base//2,j+N,q)
                        for x in vr:add(z+y+x-vr[t],base//4,j+N,q)
            continue
        for perm in PA:
            pe=[(a+(0 if kind==2 else b)*1j) for a,b in r]
            beta=p0+sum(pe[h]*(vr[t]//UNIT) for h,t in enumerate(perm))
            if not kind:
                add(beta,-base//24,j)
                add(beta,base//24,j+N)
                for h,t in enumerate(perm):
                    for x in vr:add(beta+x-vr[t],pe[h]*2,j+N)
                continue
            left,right=perm[i],perm[k]
            def row(h):
                # z_left - z_right, z0=-sum wi zi
                y=[]
                for l,c in ((left,1),(right,-1)):
                    if l==0:y.append((l,-c,vr[h+1]))
                    elif l==h+1:y.append((l,c,vr[0]))
                return y
            for q,(a,b) in enumerate(IJ):
                for u,g,d in row(a):
                    for v,h,f in row(b):
                        w=beta+d+f
                        t=g*h
                        add(w,t*(base//4),j,q)
                        # D f(z_i-z_j)^2 = -f dz^2 + f*wbar*( (1/wu + 1/wv) - sum ep/we)
                        if kind==1:
                            add(w,-t*(base//4),j+N,q)
                            for m,l in enumerate(perm):
                                cc=((int(l==u)+int(l==v))*UNIT-pe[m])*t*4
                                if cc:
                                    for x in vr:add(w+x-vr[l],cc,j+N,q)
                        else:
                            # abs(D) <= f * [(1+ sum |zeta|*bar/w) dz² + 2 bar [(zi²/w_i+zj²/w_j) + (1/w_i+1/w_j)dz²]]
                            add(w,t*(base//4),j+N,q)
                            for m,l in enumerate(perm):
                                cc=(abs(r[m][0])+abs(r[m][1])+UNIT*(int(l==left)+int(l==right)))*t*4
                                if cc:
                                    for x in vr:add(w+x-vr[l],cc,j+N,q)
                            if u==v:
                                for x in vr:add(w+x-vr[u],t*8*UNIT,j+N,q)
    return G,base,n,iq
@functools.lru_cache(None)
def table(st=5,kind=1):
    G,base,n,iq=termdict(st,kind)
    N=n+len(iq)
    C=[]
    B=[]
    iu={v:j for j,v in enumerate(iq)}
    for key,co in G.items():
        if all(z==0 for z in co.values()):continue
        v=tuple(complex(*p) for p in [(round(z.real),round(z.imag)) for z in key])
        assert all(z.real>=0 for z in v)
        row=[]
        for (q,j),c in co.items():
            if not c:continue
            row.append((q,j,c))
            if j%N in iu:row.append((q,j-j%N+n+iu[j%N],(1 if kind==2 else -1j)*c))
        B.append(v);C.append(row)
    J=np.array(B,dtype=complex)
    assert np.all(J==J.real.astype(int)+1j*J.imag.astype(int))
    Z=np.zeros((len(B),(6 if kind else 1),2*N),complex)
    for i,row in enumerate(C):
        for q,j,c in row:Z[i,q,j]=c
    assert np.max(abs(Z-Z.real.round()-1j*Z.imag.round()))==0.
    return J,Z,base
