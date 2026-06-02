import cv2
import numpy as np
import torch
from torchvision import transforms
from src.utils import config

def get_mser_regions(image,show=False):

    # mser filter for the regions

    if len(image.shape) == 3:
        gray= cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray=  image

    mser= cv2.MSER_create()

    # here is the options i used :) could be better if you play with it
    mser.setMinArea(70) 
    mser.setMaxArea(300) 
    mser.setDelta(6) 
    
    regions, _ =  mser.detectRegions(gray)
    
    bboxes= []
    h_img, w_img= image.shape[:2]

    if show:
        for p in regions:
            x, y, w, h   = cv2.boundingRect(p.reshape(-1, 1, 2))
            cv2.rectangle(image,(x, y), (x+w, y+h), (255, 0, 0), 2)
    if show:
        # show for debuginng 
        cv2.imshow("MSER Regions ", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()




    # more filters :)
    for p in regions:
        x, y, w, h = cv2.boundingRect(p.reshape(-1, 1, 2))
        # ratio filter
        aspect_ratio = w / float(h)
        if aspect_ratio <0.15 or aspect_ratio > 2.:
            continue
        # relative size filter
        if w> 0.3 * w_img or h> 0.3 * h_img:
            continue
        # size ratio filter
        if w < 0.02 * w_img or h < 0.02 * h_img:
            continue
        # size filter
        if w <10 or h< 10:
            continue
            


        # solidity filter
        solidity = len(p) / float(w * h)
        if solidity <0.1: # Filter out very sparse regions
            continue

        bboxes.append((x, y, w, h))
             
    return bboxes

def non_max_suppression(boxes, overlap_thresh=0.3):
    if len(boxes) == 0:
        return []
    boxes_array = []
    for b in boxes:
        x, y, w, h, score, label = b
        boxes_array.append([x, y, x+w, y+h, score, label])
    
    boxes_array=np.array(boxes_array)
    pick  =  []

    x1= boxes_array[:,0]
    y1= boxes_array[:,1]
    x2= boxes_array[:,2]
    y2= boxes_array[:,3]
    scores= boxes_array[:,4]

    area = (x2-x1+ 1) * (y2-y1+1)
    idxs = np.argsort(scores)

    while len(idxs) > 0:
        last= len(idxs)-1
        i   =   idxs[last]
        pick.append(i)

        xx1= np.maximum(x1[i], x1[idxs[:last]])
        yy1= np.maximum(y1[i], y1[idxs[:last]])
        xx2= np.minimum(x2[i], x2[idxs[:last]])
        yy2= np.minimum(y2[i], y2[idxs[:last]])

        w= np.maximum(0, xx2-xx1+1)
        h= np.maximum(0, yy2-yy1+1)

        overlap= (w*h) / area[idxs[:last]]

        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlap_thresh)[0])))


    result = []
    for i in pick:
        x1_val= int(boxes_array[i][0])
        y1_val= int(boxes_array[i][1])
        x2_val= int(boxes_array[i][2])
        y2_val= int(boxes_array[i][3])


        score_val= boxes_array[i][4]
        label_val=   int(boxes_array[i][5])

        result.append((x1_val, 
        y1_val, 
        x2_val-x1_val, 
        y2_val- y1_val, 
        score_val, 
        label_val))
        
    return result

def detect_digits(image, model, device, binary_model=None):
    model.eval()
    if binary_model:
        binary_model.eval()

    h_img, w_img = image.shape[:2]
    # scales = [0.5, 
    #   1.0, 2.0, 4.0, 8.0]
    # customize the scales here if you want 
    scales = []
    scales.append(0.0625)
    scales.append(0.125)
    scales.append(0.25) 
    scales.append(0.5)
    scales.append(1.0)
    # scales.append(2.0)
    # scales.append(4.0)
    # scales.append(8.0)
    mser_boxes = []

    for scale in scales:
        image_resized = cv2.resize(image, (int(w_img * scale), int(h_img * scale)))
        boxes = get_mser_regions(image_resized)
        for (x, y, w, h) in boxes:
            mser_boxes.append((int(x/scale), int(y/scale), int(w/scale), int(h/scale)))
    
    proposals= []
    coords= []
    
    for (x,y,w,h) in mser_boxes:
        # pdd
        pad_w= int(0.15 * w)
        pad_h= int(0.15 * h)
        
        x1 = max(0, x-pad_w)
        y1= max(0, y-pad_h)
        x2= min(w_img, x+w+pad_w)
        y2 = min(h_img, y+h+pad_h)
        
        roi = image[y1:y2, x1:x2]
        
        # skip zero boxes
        if roi.size== 0:
            continue
            
        proposals.append(roi)
        coords.append((x1, y1, x2-x1, y2-y1))
        
    if not proposals:
        return []

    # transform equal to the one we use in the dataset loading 
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    batch_size= 64
    detections= []
    
    for i in range(0, len(proposals), batch_size):
        batch_rois = proposals[i:i+batch_size]
        batch_coords = coords[i:i+batch_size]
        batch_tensors= []
        valid_indices= []
        
        for idx, roi in enumerate(batch_rois):
            try:
                tensor = transform(roi)
                batch_tensors.append(tensor)
                valid_indices.append(idx)
            except Exception:
                continue
                
        if not batch_tensors:
            continue
            
        input_tensor= torch.stack(batch_tensors).to(device)
        
        current_batch_indices= list(range(len(input_tensor))) 
        
        if binary_model:
            with torch.no_grad():
                bin_outputs = binary_model(input_tensor)
                bin_probs = torch.nn.functional.softmax(bin_outputs, dim=1)
                bin_scores, bin_labels = torch.max(bin_probs, 1)
                
            filtered_tensors= []
            filtered_indices= []
            
            for k, idx_in_batch in enumerate(current_batch_indices):
                if bin_labels[k].item()== 1: 
                    filtered_tensors.append(input_tensor[k])
                    filtered_indices.append(k)
            
            if not filtered_tensors:
                continue
                
            input_tensor= torch.stack(filtered_tensors).to(device)
            new_valid_indices= [valid_indices[k] for k in filtered_indices]
            valid_indices= new_valid_indices
            
        with torch.no_grad():
            outputs        = model(input_tensor)
            probs          = torch.nn.functional.softmax(outputs, dim=1)
            scores, labels = torch.max(probs, 1)
            
        for j, valid_idx in enumerate(valid_indices):
            score    = scores[j].item()
            label    = labels[j].item()
            x, y, w, h = batch_coords[valid_idx] # valid_idx is index in 'coords' list
            
            if label == config.BACKGROUND_CLASS and score> 0.5:
                continue

            if score> 0.80: 
                detections.append((x,y,w,h, score, label))
                
    final_detections = []
    
    unique_labels = set([d[5] for d in detections])
    
    for label in unique_labels:
        class_detections = [d for d in detections if d[5] == label]
        
        keep = non_max_suppression(class_detections, overlap_thresh=0.3)
        final_detections.extend(keep)
        
    return final_detections
