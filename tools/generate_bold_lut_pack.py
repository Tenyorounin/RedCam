"""Generate the v3 UltraTone photographic LUT collection from the original v2 pack and the verified slay sources. All changes are confined to the fixed creative LUT transforms."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import shutil
import numpy as np
from scipy.interpolate import PchipInterpolator

# OKLab transforms (Björn Ottosson's published colour-space equations).
M1 = np.array([[.4122214708,.5363325363,.0514459929],[.2119034982,.6806995451,.1073969566],[.0883024619,.2817188376,.6299787005]])
M2 = np.array([[.2104542553,.7936177850,-.0040720468],[1.9779984951,-2.4285922050,.4505937099],[.0259040371,.7827717662,-.8086757660]])
M1I, M2I = np.linalg.inv(M1), np.linalg.inv(M2)
KNOTS=np.array([0.,.10,.25,.43,.61,.79,.92,1.])
def preset(name, group, desc, tone, sat, hue=(), shadow=(0,0), mid=(0,0), high=(0,0), strength=75, mono=False, mono_hue=()):
    assert len(tone)==len(KNOTS)
    return dict(name=name,group=group,description=desc,tone=tone,sat=sat,hue=hue,shadow=shadow,mid=mid,high=high,strength=strength,mono=mono,mono_hue=mono_hue)
# Hue sector entries: centre (degrees OKLab), width, saturation delta, rotation degrees.
# Luminance knots are in perceptually uniform OKLab L, not gamma-encoded RGB.
P=[
preset("Natural Chrome","Everyday","Clean contrast, richer blues and greens, restrained red-orange skin", 
 [0,.099,.244,.425,.623,.806,.932,1],1.08,[(48,26,-.07,0),(145,35,.10,-3),(250,48,.11,-3)],strength=80),
preset("Soft Portrait","People","Gentle contrast, restrained red saturation, creamy highlights and natural skin",
 [0,.110,.266,.445,.615,.787,.915,1],.90,[(34,28,-.05,2),(62,25,.03,-2),(135,45,-.08,0)],shadow=(.001,-.001),high=(.003,.009),strength=80),
preset("Warm Negative","Film","Warm amber highlights, soft toe and subdued blue-green palette",
 [.10,.145,.263,.429,.620,.801,.929,1],.89,[(42,30,.09,-2),(135,36,-.12,-8),(245,42,-.08,-7)],shadow=(-.002,-.004),mid=(.002,.005),high=(.006,.018),strength=75),
preset("Vivid Slide","Film","Rich saturated landscape colours, deeper mid-shadows, clear bright highlights",
 [0,.087,.222,.410,.635,.830,.946,1],1.22,[(47,30,-.14,0),(146,38,.12,-6),(252,40,.12,2)],strength=65),
preset("Quiet Documentary","Travel","Restrained earth tones, gentle contrast and neutral highlights",
 [0,.105,.254,.436,.617,.788,.919,1],.78,[(50,32,.10,0),(125,36,-.12,-8),(230,60,-.06,-3)],shadow=(-.001,.002),mid=(.002,.004),strength=80),
preset("Teal and Amber","Cinema","Cool cyan shadows and golden mids, controlled orange skin saturation",
 [0,.090,.232,.414,.622,.811,.938,1],.98,[(42,25,.03,2),(145,40,-.06,13),(245,45,.06,-15)],shadow=(-.014,-.013),mid=(.005,.009),high=(.005,.014),strength=65),
preset("Cool Steel","Cinema","Blue-grey shadows and clean cool whites with muted yellow and green",
 [0,.096,.240,.420,.617,.795,.927,1],.83,[(48,35,-.03,0),(115,36,-.12,7),(252,42,.09,5)],shadow=(-.005,-.018),mid=(-.002,-.008),high=(-.002,-.006),strength=75),
preset("Golden Hour","Travel","Golden sunlight, warm earth and mildly cool shadows without a heavy orange cast",
 [0,.105,.257,.444,.631,.808,.932,1],1.02,[(50,30,.13,0),(110,37,-.03,-5),(250,45,-.06,-7)],shadow=(-.004,-.008),mid=(.005,.017),high=(.008,.026),strength=65),
preset("Forest","Nature","Deep green foliage, earthy yellows and protected orange-red hues",
 [0,.095,.232,.419,.623,.807,.932,1],.98,[(47,30,-.02,0),(116,25,.08,8),(145,35,.22,-6),(245,40,-.08,0)],shadow=(-.007,.003),mid=(-.004,.003),high=(.001,.003),strength=75),
preset("Coastal","Nature","Clear aqua water, blue skies, bright warm sand and a light clean tone",
 [0,.111,.263,.447,.628,.811,.934,1],1.02,[(63,25,.03,0),(190,38,.18,-5),(238,45,.13,-10)],shadow=(-.004,-.005),high=(.001,.005),strength=75),
preset("Urban Fade","Street","Matte charcoal shadows, restrained colours and slightly warm concrete",
 [.164,.195,.298,.448,.610,.779,.909,.985],.73,[(42,28,.09,0),(148,40,-.08,10),(240,45,-.07,-8)],shadow=(-.009,-.007),mid=(.002,.004),high=(.004,.008),strength=70),
preset("Night Tungsten","Night","Steel blue shadow separation, moderated warm practical lights, deep blacks",
 [0,.094,.236,.421,.622,.804,.931,1],.99,[(53,32,.06,-3),(120,30,-.12,0),(250,50,.12,-9),(325,28,.06,0)],shadow=(-.008,-.018),mid=(-.004,-.007),high=(.003,.009),strength=65),
preset("Silver Mono","Monochrome","Neutral black and white; dark blue skies and rich bright orange-red tonal separation",
 [0,.083,.226,.416,.639,.828,.944,1],0,mono=True,mono_hue=[(47,35,.060),(250,44,-.095),(145,37,.013)],strength=100),
preset("Soft Mono","Monochrome","Neutral low-contrast black and white; open shadows and gentle highlights",
 [0,.118,.273,.449,.617,.779,.907,1],0,mono=True,mono_hue=[(47,35,.035),(250,44,-.035)],strength=100),
preset("Bleach Silver","Film","Reduced saturation, silver-grey highlights and a pronounced contrast curve",
 [0,.088,.222,.411,.635,.829,.941,1],.52,[(45,30,.13,0),(245,45,-.1,-6)],shadow=(-.003,-.006),high=(0,.005),strength=70),
]
def srgb_to_linear(v):
    return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
def linear_to_srgb(v):
    v=np.clip(v,0,1)
    return np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)
def to_lab(v):
    return np.cbrt(srgb_to_linear(v)@M1.T)@M2.T
def from_lab(v):
    return (v@M2I.T)**3@M1I.T
def smooth(a,b,x):
    w=np.clip((x-a)/(b-a),0,1)
    return w*w*(3-2*w)
def sector(h,centre,width):
    d=(h-centre+180)%360-180
    return np.exp(-.5*(d/width)**2)
def gamut_safe(L,ab):
    # Continuous luminance-preserving chroma compression in linear RGB.
    # A soft knee avoids discontinuities at highly saturated gamut boundaries.
    lin=from_lab(np.column_stack((L,ab)))
    Y=np.clip(lin@np.array([.2126,.7152,.0722]),0,1)
    d=lin-Y[:,None]
    lower=-d/np.maximum(Y[:,None],1e-12)
    upper=d/np.maximum(1-Y[:,None],1e-12)
    excursion=np.maximum(lower,upper).max(axis=1)
    knee=.80
    magnitude=np.where(excursion>knee,knee+(1-knee)*np.tanh((excursion-knee)/(1-knee)),excursion)
    scale=np.divide(magnitude,excursion,out=np.ones_like(magnitude),where=excursion>1e-12)
    mapped=Y[:,None]+d*scale[:,None]
    return linear_to_srgb(mapped)
def grade(rgb,p):
    lab=to_lab(rgb); L=np.clip(lab[:,0],0,1)
    a,b=lab[:,1],lab[:,2]; C=np.hypot(a,b)
    h=np.degrees(np.arctan2(b,a))%360
    chromatic=smooth(.008,.055,C)
    T=PchipInterpolator(KNOTS,p["tone"])(L)
    if p["mono"]:
        separation=sum(sector(h,center,width)*delta for center,width,delta in p["mono_hue"])
        # Prevent brightness changes at the endpoints and fade colour weighting to neutral.
        T=np.clip(T+separation*chromatic*4*L*(1-L),0,1)
        return np.tile(linear_to_srgb(T**3)[:,None],(1,3))
    scale=np.full_like(L,p["sat"]); shift=np.zeros_like(L)
    for center,width,ds,dh in p["hue"]:
        w=sector(h,center,width)*chromatic
        scale+=w*ds; shift+=w*dh
    # Gamut-aware tone curve: scale chroma with luminance to avoid oversaturated toes.
    scale*=np.minimum(1.15,(T+.055)/(L+.055))
    # Near neutral, tiny a/b should not turn into arbitrary hue-specific shifts.
    theta=np.radians(h+shift)
    ab=np.column_stack((np.cos(theta),np.sin(theta)))*(C*scale)[:,None]
    sh=(1-smooth(.22,.64,L))*smooth(0,.13,L)
    md=smooth(.15,.45,L)*(1-smooth(.62,.94,L))
    hi=smooth(.52,.86,L)*(1-smooth(.93,1,L))
    ab+=sh[:,None]*np.array(p["shadow"])+md[:,None]*np.array(p["mid"])+hi[:,None]*np.array(p["high"])
    out=gamut_safe(np.clip(T,0,1),ab)
    # Near the upper/lower gamut limits, taper the grade on strongly saturated
    # input colours. This preserves bright coloured detail and prevents abrupt
    # colour changes at 33-point lattice boundaries. A fixed RGB function, not
    # scene-dependent adaptation. Neutral highlights keep their full tone curve.
    largest=rgb.max(axis=1); smallest=rgb.min(axis=1); span=largest-smallest
    bright_guard=smooth(.75,.96,largest)*smooth(.025,.22,span)
    dark_guard=(1-smooth(.015,.16,smallest))*smooth(.45,.80,span)*.5
    weight=(1-bright_guard)*(1-dark_guard)
    return rgb+(out-rgb)*weight[:,None]
def lattice(size):
    x=np.linspace(0,1,size); b,g,r=np.meshgrid(x,x,x,indexing="ij")
    return np.stack((r,g,b),axis=-1).reshape(-1,3)
def read_cube(path):
    size=0; rows=[]; title=None; dmin=[0,0,0]; dmax=[1,1,1]
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        if line.startswith("TITLE"): title=line[5:].strip().strip('"'); continue
        line=line.split("#")[0].strip(); parts=line.split()
        if parts[0]=="LUT_3D_SIZE": size=int(parts[1]); continue
        if parts[0]=="DOMAIN_MIN": dmin=list(map(float,parts[1:])); continue
        if parts[0]=="DOMAIN_MAX": dmax=list(map(float,parts[1:])); continue
        rows.append(list(map(float,parts)))
    v=np.array(rows)
    assert v.shape==(size**3,3) and np.all(np.isfinite(v))
    assert dmin==[0,0,0] and dmax==[1,1,1]
    return size,v,title
def tetra(rgb,table,size):
    # Same red-fastest lattice and tetrahedral interpolation as UltraTone CubeLut.sample().
    xyz=np.clip(rgb,0,1)*(size-1)
    ix=np.minimum(xyz.astype(int),size-2); f=xyz-ix
    order=np.argsort(-f,axis=1,kind="stable")
    steps=np.array([1,size,size*size])
    base=ix@steps; step1=steps[order[:,0]]; step2=steps[order[:,1]]
    i1=base+step1; i2=i1+step2; i3=base+sum(steps)
    fs=np.take_along_axis(f,order,axis=1)
    return table[base]+fs[:,0,None]*(table[i1]-table[base])+fs[:,1,None]*(table[i2]-table[i1])+fs[:,2,None]*(table[i3]-table[i2])
def write_cube(path,title,size,values,comment):
    assert values.shape==(size**3,3) and np.all(np.isfinite(values))
    assert values.min()>=-1e-8 and values.max()<=1+1e-8
    with path.open("w",encoding="utf-8",newline="\n") as f:
        f.write(f'TITLE "{title}"\n# {comment}\nLUT_3D_SIZE {size}\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n')
        np.savetxt(f,np.where(np.abs(values)<0.00000005,0.0,values),fmt="%.7f")
def filename(name): return name.replace(" ","-")+".cube"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
# CC BY 4.0 external data. We intentionally blend with identity in RGB to moderate
# the reference looks over UltraTone's existing grade. No ownership claim.
ADAPT=[
("slay-01-amber","Amber Light - slay","Golden sunlight, lightly warm contrast",.70,75),
("slay-02-fade","Matte Film - slay","Faded black point and muted colours",.65,75),
("slay-03-neon","Neon City - slay","Cyan shadows, magenta highlights, saturated city lights",.65,75),
("slay-04-film","Cinema Film - slay","Warm skin and teal shadows with deeper contrast",.67,75),
("slay-05-portrait","Gentle Portrait - slay","Soft warm skin and highlight rolloff",.75,80)
]

STRONG=[
preset("Warm Negative","Film","Warm analogue colour, creamy amber highlights, cooler muted blues and a film-like toe",
 [.12,.163,.275,.442,.639,.817,.933,1],.82,[(40,32,.13,-5),(110,35,-.20,-10),(151,38,-.20,-12),(249,47,-.15,-10)],shadow=(-.012,-.012),mid=(.012,.032),high=(.016,.046),strength=85),
preset("Vivid Slide","Film","Punchy slide-film contrast, strongly saturated blues and foliage, restrained skin",
 [0,.073,.209,.397,.654,.837,.948,1],1.40,[(47,29,-.27,0),(143,36,.16,-6),(247,43,.18,4)],shadow=(0,-.002),high=(.001,.006),strength=85),
preset("Quiet Documentary","Travel","Muted earthy documentary colour, open shadows and selective warm skin tones",
 [.035,.128,.276,.449,.621,.795,.923,1],.61,[(48,27,.20,0),(133,38,-.14,-10),(235,48,-.13,-5)],shadow=(-.006,.006),mid=(.005,.014),high=(.005,.016),strength=90),
preset("Teal and Amber","Cinema","Pronounced cyan-teal shadows with warm amber skin and highlights",
 [0,.080,.218,.406,.644,.823,.944,1],1.02,[(42,27,.04,3),(145,41,-.12,15),(248,44,.09,-24)],shadow=(-.038,-.032),mid=(.011,.024),high=(.016,.040),strength=85),
preset("Cool Steel","Cinema","Cold blue-grey shadows, reduced yellows and greens, cool clean highlights",
 [0,.089,.230,.411,.621,.806,.931,1],.72,[(47,30,-.03,0),(116,39,-.18,9),(250,45,.17,6)],shadow=(-.009,-.043),mid=(-.005,-.023),high=(-.004,-.014),strength=85),
preset("Golden Hour","Travel","Glowing gold sunlight and warm sand, cooler shadows and rich natural colour",
 [0,.110,.267,.455,.645,.823,.940,1],1.13,[(51,27,.18,-3),(111,35,.05,-9),(250,43,-.10,-8)],shadow=(-.009,-.012),mid=(.014,.040),high=(.018,.052),strength=85),
preset("Forest","Nature","Deep foliage, richer green separation, dark earthy shadows, protected skin",
 [0,.081,.214,.404,.628,.810,.936,1],1.07,[(46,29,-.08,0),(113,27,.18,8),(150,35,.31,-8),(245,39,-.18,0)],shadow=(-.022,.009),mid=(-.012,.010),high=(.003,.010),strength=85),
preset("Coastal","Nature","Strong aqua water and blue skies, luminous warm sand, clear bright coastal light",
 [0,.122,.282,.457,.635,.820,.938,1],1.16,[(59,28,.06,-2),(186,33,.30,-4),(239,44,.23,-16)],shadow=(-.011,-.010),mid=(-.008,-.006),high=(.004,.011),strength=85),
preset("Urban Fade","Street","Pronounced matte charcoal shadows, subdued city hues and warm concrete",
 [.201,.238,.331,.467,.613,.777,.906,.985],.55,[(43,28,.18,0),(143,42,-.13,12),(239,44,-.09,-9)],shadow=(-.018,-.014),mid=(.005,.010),high=(.009,.021),strength=85),
preset("Night Tungsten","Night","Rich blue-cyan night shadows with warm practical light separation and deep blacks",
 [0,.076,.215,.405,.640,.823,.940,1],1.03,[(53,30,.15,-4),(120,30,-.13,8),(251,46,.23,-12),(325,26,.10,-4)],shadow=(-.017,-.043),mid=(-.010,-.023),high=(.007,.022),strength=85),
preset("Bleach Silver","Film","High-contrast, markedly desaturated silver film with cool shadows and neutral highlights",
 [0,.066,.205,.391,.66,.846,.952,1],.33,[(45,29,.14,0),(246,43,-.07,-5)],shadow=(-.009,-.015),mid=(.001,.004),high=(.002,.008),strength=90)
]
def bold_grade(rgb,p):
    lab=to_lab(rgb); L=np.clip(lab[:,0],0,1)
    a,b=lab[:,1],lab[:,2]; C=np.hypot(a,b)
    h=np.degrees(np.arctan2(b,a))%360
    chromatic=smooth(.008,.055,C)
    T=PchipInterpolator(KNOTS,p["tone"])(L)
    scale=np.full_like(L,p["sat"]); shift=np.zeros_like(L)
    for center,width,ds,dh in p["hue"]:
        w=sector(h,center,width)*chromatic
        scale+=w*ds; shift+=w*dh
    # Preserve dark tone separation while allowing stronger targeted colour.
    scale*=np.minimum(1.17,(T+.065)/(L+.065))
    theta=np.radians(h+shift)
    ab=np.column_stack((np.cos(theta),np.sin(theta)))*(C*scale)[:,None]
    # Broad overlap between shadow, midtone, and highlight colour windows.
    sh=(1-smooth(.24,.67,L))*smooth(0,.14,L)
    md=smooth(.16,.47,L)*(1-smooth(.61,.94,L))
    hi=smooth(.52,.82,L)*(1-smooth(.90,1,L))
    ab+=sh[:,None]*np.array(p["shadow"])+md[:,None]*np.array(p["mid"])+hi[:,None]*np.array(p["high"])
    # Wide, differentiable linear-RGB toe and shoulder keep saturated
    # highlights and saturated dark channels smooth at the 33-point lattice.
    lin=from_lab(np.column_stack((np.clip(T,0,1),ab)))
    def linear_bound(x):
        lo=.018; hi=.085
        return np.where(x<lo,lo*np.exp(np.minimum(0,(x-lo)/lo)),
            np.where(x>1-hi,1-hi*np.exp(np.minimum(0,(1-hi-x)/hi)),x))
    out=linear_to_srgb(linear_bound(lin))
    # Restore intended neutral endpoints instead of forcing a raised black.
    ref=linear_to_srgb(np.clip(T,0,1)**3)
    delta=(ref-linear_to_srgb(linear_bound(np.clip(T,0,1)**3)))*(1-smooth(.02,.12,C))
    out=np.clip(out+delta[:,None],0,1)
    # A small protection only at the most saturated boundary. Unlike v2 it never
    # turns saturated high-input colours back to identity (maximum 20% blend).
    largest=rgb.max(axis=1); smallest=rgb.min(axis=1); span=largest-smallest
    guard=.20*smooth(.83,1.,largest)*smooth(.32,.77,span)
    return rgb+(out-rgb)*(1-guard[:,None])

# Original source .cube files, exact Git object hashes, retained attribution.
SLAY=[
 ("slay-01-amber","Amber Light - slay","3413ae50f42db8cd47db069aa074cc9c8f2a2ae0"),
 ("slay-02-fade","Matte Film - slay","b5b22b8c70226ebfd06ad2b1d5af9a99786ed693"),
 ("slay-03-neon","Neon City - slay","d4457d962ec8cf6d4f6fe3218f0ed0688fdc9daa"),
 ("slay-04-film","Cinema Film - slay","546e5b1f19bf2fbd85b0d782d4f46f3f1fc05008"),
 ("slay-05-portrait","Gentle Portrait - slay","930281ea509ead2d67a8a0ebce41bd0c0ab8194e"),
]
def stats(a,b):
    d=np.abs(a-b)*255
    return {"mae_8bit_equivalent":float(d.mean()),"p99_8bit_equivalent":float(np.quantile(d,.99)),"max_8bit_equivalent":float(d.max())}
def cube_from_bytes(data,n,title):
    import io
    v=np.loadtxt(io.BytesIO(data),skiprows=5)
    assert data.decode("utf-8").splitlines()[0]==f'TITLE "{title}"'
    assert v.shape==(n**3,3) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
    return v
def main():
    import zipfile
    parser=argparse.ArgumentParser(description="Regenerate v3 UltraTone LUTs from the v2 pack and verified slay source cube files")
    parser.add_argument("--baseline",required=True,type=Path)
    parser.add_argument("--external-dir",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    n33=33;n65=65;grid33=lattice(n33);grid65=lattice(n65)
    original={p["name"]:p for p in P};strong={p["name"]:p for p in STRONG};external={x[1]:x for x in SLAY}
    rng=np.random.default_rng(20261228)
    uniform=rng.uniform(0,1,(48000,3)); edge=rng.uniform(0,1,(12000,3))
    idx=rng.integers(0,3,len(edge))
    edge[np.arange(len(idx)),idx]=np.where(rng.random(len(idx))<.5,rng.uniform(0,.02,len(idx)),rng.uniform(.98,1,len(idx)))
    dark=rng.uniform(0,.2,(12000,3))
    x=np.vstack([uniform,edge,dark])
    # A separately identified moderate-colour synthetic distribution, not an actual photographic test.
    photo=np.clip(rng.uniform(.05,.95,(18000,1))+rng.normal(0,.14,(18000,3)),0,1)
    photo_lab=to_lab(photo)
    gray=np.repeat(np.linspace(0,1,4097)[:,None],3,axis=1)
    records=[]; checks=[]
    with zipfile.ZipFile(args.baseline) as z:
        manifest=json.loads(z.read("manifest.json"))
        assert manifest["version"]==2 and len(manifest["looks"])==20
        old_report=json.loads(z.read("validation.json"))
        old_checks={r["id"]:r for r in old_report["checks"]}
        for i,look in enumerate(manifest["looks"],1):
            title=look["title"]; slug=look["id"]; pre=Path(look["preview_file"]); cap=Path(look["capture_file"])
            orig33=z.read(pre.as_posix()); orig65=z.read(cap.as_posix())
            assert hashlib.sha256(orig33).hexdigest()==old_checks[slug]["preview_sha256"]
            assert hashlib.sha256(orig65).hexdigest()==old_checks[slug]["capture_sha256"]
            old65=cube_from_bytes(orig65,n65,title)
            for f in [root/pre,root/cap]: f.parent.mkdir(parents=True,exist_ok=True)
            if title in strong:
                p=strong[title]
                grade_fn=lambda data: bold_grade(data,p)
                v33=grade_fn(grid33);v65=grade_fn(grid65);reference=grade_fn(x)
                write_cube(root/pre,title,n33,v33,"Original UltraTone v3 creative look | preview 33 | display-referred sRGB RGB 0-1")
                write_cube(root/cap,title,n65,v65,"Original UltraTone v3 creative look | capture 65 | display-referred sRGB RGB 0-1")
                look.update(description=p["description"],suggested_strength_percent=p["strength"],
                    source="Original mathematical design (v3: individually strengthened)",
                    capture_generation="Direct evaluation of revised original formula at 65^3 nodes")
                status="strengthened"
            elif title in original:
                # Four deliberately retained presets: clean, portrait and two mono looks.
                (root/pre).write_bytes(orig33);(root/cap).write_bytes(orig65)
                reference=grade(x,original[title])
                status="unchanged"
            else:
                source_slug,_,source_sha=external[title]
                source_file=args.external_dir/(source_slug+".cube")
                data=source_file.read_bytes()
                assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==source_sha
                ns,raw,raw_title=read_cube(source_file)
                assert ns==33 and raw.min()>=0 and raw.max()<=1
                # Restore full licensed source strength; no identity dilution.
                v33=raw;v65=tetra(grid65,raw,n33);reference=tetra(x,raw,n33)
                write_cube(root/pre,title,n33,v33,"From slay (slaycamera.com), CC BY 4.0 | full source strength | title adapted")
                write_cube(root/cap,title,n65,v65,"From slay (slaycamera.com), CC BY 4.0 | full source strength | 65^3 tetrahedral resampling")
                look.update(source=f"slaycamera/luts {source_slug}, CC BY 4.0; original full strength",
                    suggested_strength_percent=100,capture_generation="Tetrahedral resampling of full-strength 33^3 source; no identity dilution")
                status="restored source strength"
            # Re-read the stored files when validating, not just the generation arrays.
            s33,v33,t33=read_cube(root/pre);s65,v65,t65=read_cube(root/cap)
            assert s33==33 and s65==65 and t33==title and t65==title
            assert v33.min()>=0 and v33.max()<=1 and v65.min()>=0 and v65.max()<=1
            common=v65.reshape(65,65,65,3)[::2,::2,::2].reshape(-1,3)
            assert np.array_equal(common.astype(np.float32).view(np.uint32),v33.astype(np.float32).view(np.uint32)),title
            ramps={}
            for n,v in [(33,v33),(65,v65)]:
                g=tetra(gray,v,n);l=g@np.array([.2126,.7152,.0722])
                d=np.diff(l).min()
                assert d>-1e-6,(title,n,d)
                ramps[str(n)]={"minimum_luma_step":float(d),"black":g[0].tolist(),"white":g[-1].tolist()}
            p_fit=tetra(x,v33,33);c_fit=tetra(x,v65,65)
            old_photo=tetra(photo,old65,65);new_photo=tetra(photo,v65,65)
            old_shift=float(np.abs(old_photo-photo).mean()*255)
            new_shift=float(np.abs(new_photo-photo).mean()*255)
            old_ab=float(np.linalg.norm(to_lab(old_photo)[:,1:]-photo_lab[:,1:],axis=1).mean())
            new_ab=float(np.linalg.norm(to_lab(new_photo)[:,1:]-photo_lab[:,1:],axis=1).mean())
            pair=stats(p_fit,c_fit)
            if status!="unchanged":
                assert new_shift>old_shift*1.2,(title,old_shift,new_shift)
            if status=="strengthened":
                assert pair["p99_8bit_equivalent"]<1.5,(title,pair)
            checks.append(dict(id=slug,title=title,status=status,preview_sha256=sha(root/pre),capture_sha256=sha(root/cap),
              preview_rows=len(v33),capture_rows=len(v65),shared_nodes_bit_exact=True,
              preview_formula_or_source_error=stats(p_fit,reference),capture_formula_or_source_error=stats(c_fit,reference),
              preview_vs_capture_error=pair,simulated_fp16_preview_vs_float_capture_error=stats(tetra(x,v33.astype(np.float16).astype(np.float32),33),c_fit),
              neutral_ramp=ramps,moderate_colour_sample_old_rgb_shift_8bit=old_shift,moderate_colour_sample_new_rgb_shift_8bit=new_shift,
              moderate_colour_sample_old_oklab_ab_shift=old_ab,moderate_colour_sample_new_oklab_ab_shift=new_ab))
            records.append(look)
            print(f"{i:02} {title:24} {status:25} RGB shift {old_shift:5.2f} -> {new_shift:5.2f}, preview/capture p99 {pair['p99_8bit_equivalent']:.3f}",flush=True)
        licenses=root/"licenses";licenses.mkdir(exist_ok=True)
        (licenses/"SLAY-LICENSE.txt").write_bytes(z.read("licenses/SLAY-LICENSE.txt"))
        attr="LUTs from slay (https://slaycamera.com), CC BY 4.0. License: https://creativecommons.org/licenses/by/4.0/\nRepository: https://github.com/slaycamera/luts\nSource creator does not endorse UltraTone.\n\n"
        for slug,title,gitsha in SLAY:
            attr+=f"{title}\nSource: https://github.com/slaycamera/luts/blob/main/luts/{slug}.cube\nGit blob: {gitsha}\nVersion 3: full-strength source transform, renamed; resampled with tetrahedral interpolation to 65 points for capture. The previous identity dilution has been removed.\n\n"
        (licenses/"SOURCE-ATTRIBUTION.txt").write_text(attr,encoding="utf-8")
    manifest=dict(version=3,preview_size=33,capture_size=65,input_domain=[0,1],ordering="red fastest",looks=records)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    with (root/"manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    report=dict(version=3,validation="Mathematical LUT tests, not an Android device or photographic quality test",preview_size=33,capture_size=65,original_count=15,external_count=5,
        sample_count=len(x),sample_distribution={"uniform":len(uniform),"near_gamut_boundary":len(edge),"dark":len(dark)},
        moderate_colour_sample_count=len(photo),neutral_samples=len(gray),checks=checks)
    (root/"validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    assert len(list(root.rglob("*.cube")))==40
    shutil.copyfile(__file__,root/"generate_bold_lut_pack.py")
    changed=[c for c in checks if c["status"]=="strengthened"]
    print("Mean RGB shift ratio of strengthened originals",sum(c["moderate_colour_sample_new_rgb_shift_8bit"] for c in changed)/sum(c["moderate_colour_sample_old_rgb_shift_8bit"] for c in changed))
if __name__=="__main__":
    main()
