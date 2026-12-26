"""Generate exact rank-two counterexamples for residual cases, using a sphere search."""
from pair_dual import F,Path,np,json,cases,opponent,save,bounds,block
from scipy.optimize import minimize


def solve(p):
    r,s,y,t,yt,a,c,w,h,k,j,b,o=map(float,p)
    L=np.linalg.cholesky([[w,a,c],[a,y,yt],[c,yt,t]])
    H=np.linalg.cholesky([[h,j],[j,k]])
    W,Y,T=L
    eps=r-y
    def value(z):
        d=z.reshape(3,2)
        yn,tn=np.vstack([Y,T])+b*H@d.T
        nr,ns=yn@yn+eps,tn@tn+eps
        f,g=W@yn,W@tn
        grad=o*b*np.outer(W-yn*(f/nr),H[0])/np.sqrt(nr)
        grad-=o*b*np.outer(W-tn*(g/ns),H[1])/np.sqrt(ns)
        return o*(f/np.sqrt(nr)-g/np.sqrt(ns)),grad.ravel()
    rng=np.random.default_rng(882)
    sol=None
    for z in [np.zeros(6),*rng.normal(size=(8,6))]:
        res=minimize(value,z/max(1,np.linalg.norm(z)),method="SLSQP",jac=True,
                     constraints=[dict(type="ineq",fun=lambda x:1-x@x,jac=lambda x:-2*x)],
                     options=dict(ftol=1e-13,maxiter=250))
        if sol is None or res.fun<sol.fun: sol=res
        if res.fun<0:
            coeff=np.linalg.solve(L.T,res.x.reshape(3,2))@np.linalg.inv(H)
            for eps0 in (1e-8,1e-11,1e-13):
                edit=[str(F(float(x))) for x in (coeff*b*(1-eps0)/max(1,np.linalg.norm(res.x))).flat]
                if opponent(p,edit): return {"edit":edit}
    print("minimum x32",32*sol.fun,flush=True)
    lo,hi,cap=bounds(p)
    # Diagonalize the input quadratic. Optimize the multiplier on the sphere
    # in this basis, then replay in the original basis with rational arithmetic.
    def eig(q):
        Q=H.T@np.diag([1.,-q*q])@H
        e,v=np.linalg.eigh(Q)
        d0=o*np.outer(W,H[0]-q*H[1])@v
        d1=2*(np.outer(Y,H[0])-q*q*np.outer(T,H[1]))@v
        xx,xy,yy=(np.sum(x*z,axis=0) for x,z in [(d0,d0),(d0,d1),(d1,d1)])
        def solve_mu(lam):
            a1,a2=np.maximum(0.,xx+lam*(2*xy+lam*yy))
            e1,e2=lam*e
            low=max(0.,-e1,-e2)
            high=low+np.sqrt(a1+a2)/(2*b)+1e-15
            for _ in range(39):
                m=(low+high)/2
                if a1/(m+e1)**2+a2/(m+e2)**2>4*b*b: low=m
                else: high=m
            val=o*(a-q*c)+lam*(r-q*q*s)-high*b*b-.25*(a1/(high+e1)+a2/(high+e2))
            return float(val),float(high)
        return solve_mu
    proof=[]
    from scipy.optimize import minimize_scalar
    def split(x1,x2,depth):
        l,u=lo+(hi-lo)*x1,lo+(hi-lo)*x2
        m=float((l+u)/2)
        assert m>0
        left,right=eig(float(l)),eig(float(u))
        lam=-o*c/(2*max(m,.01)*s)
        scale=max(abs(lam),.001)
        penalty=float((u-l)**2*cap/4)
        def objective(x):
            v=lam+x*scale
            return -(min(left(v)[0],right(v)[0])-max(0,-v)*penalty)
        best=minimize_scalar(objective,bounds=(-500,500),method="bounded",options=dict(xatol=1e-10))
        if best.fun<0:
            v=lam+best.x*scale
            pars=[str(F(x)) for x in (v,left(v)[1],right(v)[1])]
            if block(p,l,u,cap,pars):
                proof.append([str(x2),pars])
                return True
        if depth==0: return False
        mid=(x1+x2)/2
        return split(x1,mid,depth-1) and split(mid,x2,depth-1)
    if split(F(0),F(1),21):
        return {"proof":proof}
    return {}


if __name__=="__main__":
    data=json.loads(Path("results/pair_statistics.json").read_bytes())
    answers=json.loads(Path("results/pair_dual.json").read_bytes())
    for k,p in cases(data):
        if k in answers and not answers[k]:
            answers[k]=solve(p)
            print(k,list(answers[k]),flush=True)
    save(Path("results/pair_proofs.json"),answers)
