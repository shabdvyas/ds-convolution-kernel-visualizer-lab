#!/usr/bin/env python3
"""Convolution kernels from scratch: edge, blur and sharpen filters applied to a synthetic image with ASCII output."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

KERNELS={
 "identity":[[0,0,0],[0,1,0],[0,0,0]],
 "blur":[[1/9]*3 for _ in range(3)],
 "sharpen":[[0,-1,0],[-1,5,-1],[0,-1,0]],
 "sobel_x":[[-1,0,1],[-2,0,2],[-1,0,1]],
 "sobel_y":[[-1,-2,-1],[0,0,0],[1,2,1]],
 "emboss":[[-2,-1,0],[-1,1,1],[0,1,2]],
}

def convolve(img,kernel):
    h,w=len(img),len(img[0]); kh,kw=len(kernel),len(kernel[0])
    ph,pw=kh//2,kw//2; out=[[0.0]*w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            total=0.0
            for a in range(kh):
                for b in range(kw):
                    ii,jj=i+a-ph,j+b-pw
                    if 0<=ii<h and 0<=jj<w: total+=img[ii][jj]*kernel[a][b]
            out[i][j]=total
    return out

def render(img,title):
    chars=" .:-=+*#%@"
    flat=[v for row in img for v in row]; lo,hi=min(flat),max(flat); span=(hi-lo) or 1
    print(title)
    for row in img:
        print("".join(chars[int((v-lo)/span*(len(chars)-1))]*2 for v in row))
    print(f" range [{lo:.2f}, {hi:.2f}] mean={mean(flat):.3f}")

def make_image(size=14):
    img=[[0.15]*size for _ in range(size)]
    for i in range(size):
        for j in range(size):
            if 3<=i<10 and 3<=j<10: img[i][j]=0.9
            if (i-6)**2+(j-6)**2<=4: img[i][j]=0.35
    return img

def main():
    print("=== Convolution Kernel Visualizer Lab ===")
    img=make_image(); render(img,"Original synthetic image:")
    for name in ("blur","sharpen","sobel_x","sobel_y","emboss"):
        render(convolve(img,KERNELS[name]),f"After {name} kernel:")
    gx=convolve(img,KERNELS["sobel_x"]); gy=convolve(img,KERNELS["sobel_y"])
    mag=[[math.hypot(gx[i][j],gy[i][j]) for j in range(len(img[0]))] for i in range(len(img))]
    render(mag,"Gradient magnitude (edge strength):")
    print("CNNs learn kernels like these automatically from data.")

if __name__=="__main__":
    main()
