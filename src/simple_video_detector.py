import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0
import os
import logging

# Setup logging
logger = logging.getLogger(__name__)

class EfficientNetDeepfake(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetDeepfake, self).__init__()
        
        try:
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            if pretrained:
                self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
            else:
                self.backbone = efficientnet_b0(weights=None)
        except ImportError:
            # Fallback for older PyTorch versions
            self.backbone = efficientnet_b0(pretrained=pretrained)
        
        in_features = self.backbone.classifier[1].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class FaceExtractor:
    def __init__(self):
        """Initialize with Haar cascade (most reliable fallback)"""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            
            # Test if cascade loaded properly
            if self.face_cascade.empty():
                raise Exception("Could not load Haar cascade")
                
        except Exception as e:
            logger.error(f"Error loading face cascade: {str(e)}")
            raise Exception(f"Could not initialize face detector: {str(e)}")
    
    def extract_faces(self, frame, min_face_size=50):
        """Extract faces from frame using Haar cascade"""
        try:
            # Ensure frame is valid
            if frame is None or frame.size == 0:
                return []
            
            # Convert to grayscale
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=4,
                minSize=(min_face_size, min_face_size)
            )
            
            face_images = []
            h, w = frame.shape[:2]
            
            for (x, y, fw, fh) in faces:
                # Skip small faces
                if fw < min_face_size or fh < min_face_size:
                    continue
                
                # Add 20% padding around face
                pad_x = int(fw * 0.2)
                pad_y = int(fh * 0.2)
                
                # Calculate padded coordinates
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w, x + fw + pad_x)
                y2 = min(h, y + fh + pad_y)
                
                # Extract face region
                face_region = frame[y1:y2, x1:x2]
                
                if face_region.size > 0 and face_region.shape[0] > 0 and face_region.shape[1] > 0:
                    # Convert BGR to RGB and then to PIL Image
                    if len(face_region.shape) == 3:
                        face_rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
                    else:
                        face_rgb = cv2.cvtColor(face_region, cv2.COLOR_GRAY2RGB)
                    
                    face_pil = Image.fromarray(face_rgb)
                    face_images.append(face_pil)
            
            return face_images
            
        except Exception as e:
            logger.error(f"Error extracting faces: {str(e)}")
            return []

class SimpleVideoDetector:
    def __init__(self, model_path, device='cuda'):
        """Initialize the simplified video deepfake detector"""
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load the trained model
        try:
            self.model = EfficientNetDeepfake(num_classes=2, pretrained=False)
            
            # Load state dict with proper error handling
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model = self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise Exception(f"Could not load model: {str(e)}")
        
        # Initialize face extractor
        try:
            self.face_extractor = FaceExtractor()
        except Exception as e:
            logger.error(f"Error initializing face extractor: {str(e)}")
            raise Exception(f"Could not initialize face extractor: {str(e)}")
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_frames(self, video_path, max_frames=30):
        """Extract frames uniformly from video"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video file: {video_path}")
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            logger.info(f"Video info - Total frames: {total_frames}, FPS: {fps}")
            
            if total_frames == 0:
                cap.release()
                raise ValueError("Video has no frames")
            
            # Calculate frame indices to extract uniformly
            if total_frames <= max_frames:
                frame_indices = list(range(total_frames))
            else:
                step = total_frames // max_frames
                frame_indices = list(range(0, total_frames, step))[:max_frames]
            
            frames = []
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    frames.append(frame)
                else:
                    logger.warning(f"Could not read frame {idx}")
            
            cap.release()
            logger.info(f"Extracted {len(frames)} frames from video")
            return frames
            
        except Exception as e:
            logger.error(f"Error extracting frames: {str(e)}")
            if 'cap' in locals():
                cap.release()
            raise Exception(f"Could not extract frames from video: {str(e)}")
    
    def predict_face(self, face_image):
        """Predict if a face is fake or real"""
        try:
            face_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(face_tensor)
                probabilities = torch.softmax(output, dim=1)
                fake_prob = probabilities[0][1].item()
            
            return fake_prob
            
        except Exception as e:
            logger.error(f"Error predicting face: {str(e)}")
            # Return neutral probability on error
            return 0.5
    
    def analyze_video(self, video_path, max_frames=30, threshold=0.5):
        """
        Analyze video for deepfakes
        
        Returns:
            Dictionary with results
        """
        try:
            logger.info(f"Analyzing video: {video_path}")
            
            # Extract frames
            frames = self.extract_frames(video_path, max_frames)
            
            if not frames:
                return {"error": "No frames could be extracted from the video"}
            
            # Analyze faces in all frames
            all_face_probabilities = []
            frames_with_faces = 0
            
            for i, frame in enumerate(frames):
                faces = self.face_extractor.extract_faces(frame)
                
                if faces:
                    frames_with_faces += 1
                    for face in faces:
                        fake_prob = self.predict_face(face)
                        all_face_probabilities.append(fake_prob)
                        logger.debug(f"Frame {i}: Face probability = {fake_prob:.3f}")
            
            if not all_face_probabilities:
                return {"error": "No faces detected in the video. Please ensure the video contains visible faces."}
            
            # Calculate results
            avg_fake_prob = np.mean(all_face_probabilities)
            max_fake_prob = np.max(all_face_probabilities)
            min_fake_prob = np.min(all_face_probabilities)
            std_fake_prob = np.std(all_face_probabilities)
            fake_faces = sum(1 for p in all_face_probabilities if p > threshold)
            
            prediction = "FAKE" if avg_fake_prob > threshold else "REAL"
            confidence = avg_fake_prob if avg_fake_prob > threshold else 1 - avg_fake_prob
            
            results = {
                "prediction": prediction,
                "confidence": confidence,
                "average_fake_probability": avg_fake_prob,
                "max_fake_probability": max_fake_prob,
                "min_fake_probability": min_fake_prob,
                "std_fake_probability": std_fake_prob,
                "total_faces": len(all_face_probabilities),
                "fake_faces": fake_faces,
                "frames_analyzed": len(frames),
                "frames_with_faces": frames_with_faces,
                "face_probabilities": all_face_probabilities
            }
            
            logger.info(f"Analysis complete: {prediction} (confidence: {confidence:.3f})")
            return results
            
        except Exception as e:
            error_msg = f"Analysis failed: {str(e)}"
            logger.error(error_msg)
            return {"error": error_msg}