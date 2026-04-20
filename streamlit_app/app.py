import streamlit as st
import cv2, numpy as np, pickle, os
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.measure import label, regionprops
from scipy.stats import skew, kurtosis
import pandas as pd
from PIL import Image

# Load saved pipeline artifacts
ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model_artifacts')

def load_artifact(name):
    with open(os.path.join(ARTIFACT_DIR, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)

imputer         = load_artifact('imputer')
scaler          = load_artifact('scaler')
selector        = load_artifact('selector')
model           = load_artifact('best_model')
le              = load_artifact('label_encoder')
selected_feats  = load_artifact('selected_feats')
best_model_name = load_artifact('best_model_name')

FIXED_SIZE = (256, 256)

# Feature helpers (identical to training pipeline)
def safe_stat(func, arr, default=0.0):
    arr = np.asarray(arr).astype(np.float32).ravel()
    if arr.size == 0:
        return float(default)
    try:
        val = func(arr)
        return float(default) if (np.isnan(val) or np.isinf(val)) else float(val)
    except:
        return float(default)

def create_banana_mask(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    m1 = cv2.inRange(hsv, np.array([20,40,40],np.uint8),  np.array([85,255,255],np.uint8))
    m2 = cv2.inRange(hsv, np.array([10,80,80],np.uint8),  np.array([35,255,255],np.uint8))
    m3 = cv2.inRange(hsv, np.array([0, 30,20],np.uint8),  np.array([20,200,180],np.uint8))
    mask = cv2.bitwise_or(m1, cv2.bitwise_or(m2, m3))
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == idx, 255, 0).astype(np.uint8)
    return mask

def create_lesion_mask(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    h,s,v = cv2.split(hsv); l,a,b = cv2.split(lab)
    cond1 = (h<=25)&(s>=30)&(v<=120)
    lesion = np.where((cond1&(a>=130))|(cond1&(v<=60)), 255, 0).astype(np.uint8)
    kernel = np.ones((3,3), np.uint8)
    lesion = cv2.morphologyEx(lesion, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(lesion, cv2.MORPH_CLOSE, kernel)

def extract_all_features(img_bgr):
    img_bgr  = cv2.resize(img_bgr, FIXED_SIZE)
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img_hsv  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_lab  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    feats = {}
    for i,ch in enumerate(['r','g','b']):
        c=img_rgb[:,:,i]
        feats[f'rgb_mean_{ch}']=float(np.mean(c)); feats[f'rgb_std_{ch}']=float(np.std(c))
        feats[f'rgb_skew_{ch}']=safe_stat(skew,c)
    for i,ch in enumerate(['h','s','v']):
        c=img_hsv[:,:,i]; feats[f'hsv_mean_{ch}']=float(np.mean(c)); feats[f'hsv_std_{ch}']=float(np.std(c))
    for i,ch in enumerate(['l','a','b']):
        c=img_lab[:,:,i]; feats[f'lab_mean_{ch}']=float(np.mean(c)); feats[f'lab_std_{ch}']=float(np.std(c))
    feats['gray_mean']=float(np.mean(img_gray)); feats['gray_std']=float(np.std(img_gray))
    feats['gray_skew']=safe_stat(skew,img_gray); feats['gray_kurtosis']=safe_stat(kurtosis,img_gray)
    hd,_=np.histogram(img_gray,bins=256,range=(0,256),density=True)
    feats['gray_entropy']=float(-np.sum(hd*np.log2(hd+1e-12)))
    for i,ch in enumerate(['r','g','b']):
        h=cv2.calcHist([img_rgb],[i],None,[8],[0,256]).flatten(); h=h/(h.sum()+1e-12)
        for j,v in enumerate(h): feats[f'rgb_hist_{ch}_{j}']=float(v)
    glcm=graycomatrix(img_gray,distances=[1,2],angles=[0,np.pi/4,np.pi/2,3*np.pi/4],levels=256,symmetric=True,normed=True)
    for prop in ['contrast','correlation','energy','homogeneity']:
        vals=graycoprops(glcm,prop).flatten()
        feats[f'glcm_{prop}_mean']=float(np.mean(vals)); feats[f'glcm_{prop}_std']=float(np.std(vals))
    lbp=local_binary_pattern(img_gray,8,1,method='uniform'); nb=int(lbp.max())+1
    h2,_=np.histogram(lbp.ravel(),bins=nb,range=(0,nb),density=True)
    for i,v in enumerate(h2): feats[f'lbp_hist_{i}']=float(v)
    feats['lbp_mean']=float(np.mean(lbp)); feats['lbp_std']=float(np.std(lbp))
    mask=create_banana_mask(img_rgb); lbl=label(mask>0); props=regionprops(lbl)
    sk=['leaf_area','leaf_perimeter','leaf_bbox_w','leaf_bbox_h','leaf_aspect_ratio',
        'leaf_extent','leaf_solidity','leaf_equiv_diameter','leaf_eccentricity']
    if len(props)==0:
        for k in sk: feats[k]=0.0
    else:
        r=max(props,key=lambda x:x.area); minr,minc,maxr,maxc=r.bbox; bh=maxr-minr; bw=maxc-minc
        feats['leaf_area']=float(r.area); feats['leaf_perimeter']=float(r.perimeter)
        feats['leaf_bbox_w']=float(bw); feats['leaf_bbox_h']=float(bh)
        feats['leaf_aspect_ratio']=float(bw/(bh+1e-12)); feats['leaf_extent']=float(r.extent)
        feats['leaf_solidity']=float(r.solidity); feats['leaf_equiv_diameter']=float(r.equivalent_diameter_area)
        feats['leaf_eccentricity']=float(r.eccentricity)
    hv=hog(img_gray,orientations=9,pixels_per_cell=(32,32),cells_per_block=(2,2),block_norm='L2-Hys',feature_vector=True)
    for i,v in enumerate(hv): feats[f'hog_{i}']=float(v)
    gx=cv2.Sobel(img_gray,cv2.CV_64F,1,0,ksize=3); gy=cv2.Sobel(img_gray,cv2.CV_64F,0,1,ksize=3)
    gm=np.sqrt(gx**2+gy**2); feats['grad_mean']=float(np.mean(gm)); feats['grad_std']=float(np.std(gm))
    lm=create_lesion_mask(img_rgb); bm=create_banana_mask(img_rgb); lm=cv2.bitwise_and(lm,lm,mask=bm)
    lprops=regionprops(label(lm>0)); ba=np.sum(bm>0); la=np.sum(lm>0)
    feats['lesion_area']=float(la); feats['lesion_ratio']=float(la/(ba+1e-12)); feats['lesion_count']=float(len(lprops))
    if len(lprops)==0:
        feats['lesion_mean_area']=feats['lesion_largest_area']=feats['lesion_perimeter_sum']=0.0
    else:
        ar=[p.area for p in lprops]; pe=[p.perimeter for p in lprops]
        feats['lesion_mean_area']=float(np.mean(ar)); feats['lesion_largest_area']=float(np.max(ar))
        feats['lesion_perimeter_sum']=float(np.sum(pe))
    return feats

def predict_ripeness(pil_image):
    img_array = np.array(pil_image.convert('RGB'))
    img_bgr   = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    feats     = extract_all_features(img_bgr)
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'OUTPUT', 'train_all_features.csv')
    feature_names = pd.read_csv(csv_path).columns[2:].tolist()
    fv = np.array([[feats.get(f, 0.0) for f in feature_names]])
    fv = imputer.transform(fv)
    fv = scaler.transform(fv)
    fv = selector.transform(fv)
    pred  = le.inverse_transform([model.predict(fv)[0]])[0]
    conf  = float(np.max(model.predict_proba(fv)[0])) if hasattr(model,'predict_proba') else None
    return pred, conf

# Streamlit UI
st.set_page_config(page_title="Banana Ripeness Classifier", page_icon="🍌", layout="centered")
st.title("🍌 Banana Ripeness Classifier")
st.markdown(f"**Model:** {best_model_name}  |  **Features used:** {len(selected_feats)}")
st.markdown("---")
st.subheader("Upload a banana image to classify its ripeness stage.")

uploaded = st.file_uploader("Choose an image...", type=["jpg","jpeg","png","bmp","webp"])

COLORS = {"unripe":"#4CAF50","ripe":"#FFC107","overripe":"#FF9800","rotten":"#795548"}
EMOJI  = {"unripe":"🟢","ripe":"🟡","overripe":"🟠","rotten":"🟤"}
DESC   = {
    "unripe"  : "The banana is green and firm. Not yet ready to eat.",
    "ripe"    : "The banana is yellow and ready to eat. Best flavor.",
    "overripe": "The banana is soft with brown spots. Great for baking.",
    "rotten"  : "The banana is heavily darkened and decayed. Not edible.",
}

if uploaded:
    image = Image.open(uploaded)
    c1, c2 = st.columns(2)
    with c1:
        st.image(image, caption="Uploaded Image", use_column_width=True)
    with c2:
        with st.spinner("Classifying..."):
            pred, conf = predict_ripeness(image)
        color = COLORS.get(pred,"#333"); emoji = EMOJI.get(pred,"?")
        st.markdown(
            f'<div style="background:{color};padding:20px;border-radius:12px;text-align:center;">'
            f'<h2 style="color:white;">{emoji} {pred.upper()}</h2></div>',
            unsafe_allow_html=True)
        if conf is not None:
            st.metric("Confidence", f"{conf*100:.1f}%")
        st.markdown("**What this means:**")
        st.info(DESC.get(pred,"Unknown class."))

st.markdown("---")
st.caption("Lab Activity 5 - Image Classification using Handcrafted Features")

