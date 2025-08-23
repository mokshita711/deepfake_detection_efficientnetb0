import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0
import os
import matplotlib.pyplot as plt
from collections import Counter
import argparse
import dlib
from scipy.spatial import distance as dist

# Your existing model class
class EfficientNetDeepfake(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetDeepfake, self).__init__()
        
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        if pretrained:
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        else:
            self.backbone = efficientnet_b0(weights=None)
        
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
    def __init__(self, detector_type='opencv'):
        """
        Initialize face detector
        
        Args:
            detector_type: 'opencv', 'dlib', or 'mtcnn'
        """
        self.detector_type = detector_type
        
        if detector_type == 'opencv':
            # Load OpenCV's DNN face detector (more accurate than Haar cascades)
            self.net = cv2.dnn.readNetFromTensorflow(
                'opencv_face_detector_uint8.pb',
                'opencv_face_detector.pbtxt'
            )
            self.confidence_threshold = 0.5
            
        elif detector_type == 'dlib':
            # Load dlib's face detector
            self.detector = dlib.get_frontal_face_detector()
            
        elif detector_type == 'mtcnn':
            try:
                from mtcnn import MTCNN
                self.detector = MTCNN()
            except ImportError:
                print("MTCNN not installed. Install with: pip install mtcnn")
                raise
        else:
            # Fallback to Haar cascade
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
    
    def detect_faces_opencv_dnn(self, frame):
        """Detect faces using OpenCV DNN"""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123])
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                faces.append((x1, y1, x2-x1, y2-y1, confidence))
        return faces
    
    def detect_faces_dlib(self, frame):
        """Detect faces using dlib"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        face_coords = []
        for face in faces:
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            face_coords.append((x, y, w, h, 1.0))  # confidence = 1.0 for dlib
        return face_coords
    
    def detect_faces_mtcnn(self, frame):
        """Detect faces using MTCNN"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.detector.detect_faces(rgb_frame)
        faces = []
        for face_data in result:
            x, y, w, h = face_data['box']
            confidence = face_data['confidence']
            if confidence > 0.9:  # High confidence threshold for MTCNN
                faces.append((x, y, w, h, confidence))
        return faces
    
    def detect_faces_haar(self, frame):
        """Detect faces using Haar cascade (fallback)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        face_coords = []
        for (x, y, w, h) in faces:
            face_coords.append((x, y, w, h, 1.0))
        return face_coords
    
    def extract_faces(self, frame, padding=0.2, min_face_size=50):
        """
        Extract faces from frame
        
        Args:
            frame: Input frame (BGR)
            padding: Additional padding around face (as fraction of face size)
            min_face_size: Minimum face size to consider
        
        Returns:
            List of face images (PIL Images)
        """
        try:
            if self.detector_type == 'opencv':
                faces = self.detect_faces_opencv_dnn(frame)
            elif self.detector_type == 'dlib':
                faces = self.detect_faces_dlib(frame)
            elif self.detector_type == 'mtcnn':
                faces = self.detect_faces_mtcnn(frame)
            else:
                faces = self.detect_faces_haar(frame)
        except Exception as e:
            print(f"Face detection error: {e}, falling back to Haar cascade")
            faces = self.detect_faces_haar(frame)
        
        face_images = []
        h, w = frame.shape[:2]
        
        for (x, y, fw, fh, confidence) in faces:
            # Skip small faces
            if fw < min_face_size or fh < min_face_size:
                continue
            
            # Add padding
            pad_x = int(fw * padding)
            pad_y = int(fh * padding)
            
            # Calculate padded coordinates
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + fw + pad_x)
            y2 = min(h, y + fh + pad_y)
            
            # Extract face region
            face_region = frame[y1:y2, x1:x2]
            
            if face_region.size > 0:
                # Convert BGR to RGB
                face_rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
                # Convert to PIL Image
                face_pil = Image.fromarray(face_rgb)
                face_images.append({
                    'image': face_pil,
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence
                })
        
        return face_images

class VideoDeepfakeDetector:
    def __init__(self, model_path, device='cuda', face_detector_type='opencv'):
        """
        Initialize the video deepfake detector with face extraction
        
        Args:
            model_path: Path to the trained model (.pth file)
            device: Device to run inference on ('cuda' or 'cpu')
            face_detector_type: Type of face detector to use
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load the trained model
        self.model = EfficientNetDeepfake(num_classes=2, pretrained=False)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Initialize face extractor
        self.face_extractor = FaceExtractor(detector_type=face_detector_type)
        
        # Define transforms (same as training)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print("Model and face detector loaded successfully!")
    
    def extract_frames(self, video_path, max_frames=30, sampling_method='uniform'):
        """Extract frames from video"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s duration")
        
        frames = []
        
        if sampling_method == 'uniform':
            if total_frames <= max_frames:
                frame_indices = list(range(total_frames))
            else:
                step = total_frames // max_frames
                frame_indices = list(range(0, total_frames, step))[:max_frames]
        
        elif sampling_method == 'random':
            import random
            frame_indices = sorted(random.sample(range(total_frames), 
                                               min(max_frames, total_frames)))
        else:
            raise ValueError("sampling_method must be 'uniform' or 'random'")
        
        print(f"Extracting {len(frame_indices)} frames...")
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                frames.append(frame)
            
            if len(frames) % 10 == 0:
                print(f"Extracted {len(frames)} frames...")
        
        cap.release()
        print(f"Successfully extracted {len(frames)} frames")
        return frames
    
    def predict_face(self, face_image):
        """
        Predict if a single face is fake or real
        
        Args:
            face_image: PIL Image of face
        
        Returns:
            (prediction, fake_probability)
        """
        # Transform the face
        face_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(face_tensor)
            probabilities = torch.softmax(output, dim=1)
            fake_prob = probabilities[0][1].item()
            prediction = 1 if fake_prob > 0.5 else 0  # 1 = fake, 0 = real
        
        return prediction, fake_prob
    
    def predict_video(self, video_path, max_frames=30, sampling_method='uniform', 
                     aggregation_method='average', threshold=0.5, min_faces_per_frame=1):
        """
        Predict if a video is fake or real by analyzing faces
        
        Args:
            video_path: Path to the video file
            max_frames: Maximum number of frames to analyze
            sampling_method: 'uniform' or 'random' frame sampling
            aggregation_method: How to combine face predictions
            threshold: Threshold for fake classification
            min_faces_per_frame: Minimum faces required per frame to analyze
        
        Returns:
            Dictionary with prediction results
        """
        print(f"\n=== Analyzing Video: {os.path.basename(video_path)} ===")
        
        # Extract frames
        frames = self.extract_frames(video_path, max_frames, sampling_method)
        
        if not frames:
            return {"error": "No frames could be extracted from the video"}
        
        # Extract faces and predict
        print("Extracting faces and analyzing...")
        all_face_predictions = []
        all_face_probabilities = []
        frames_with_faces = 0
        total_faces_detected = 0
        frame_results = []
        
        for i, frame in enumerate(frames):
            # Extract faces from frame
            faces = self.face_extractor.extract_faces(frame)
            
            if len(faces) < min_faces_per_frame:
                print(f"Frame {i+1}: No sufficient faces detected (found {len(faces)})")
                continue
            
            frames_with_faces += 1
            frame_face_predictions = []
            frame_face_probabilities = []
            
            # Analyze each face in the frame
            for face_data in faces:
                pred, prob = self.predict_face(face_data['image'])
                frame_face_predictions.append(pred)
                frame_face_probabilities.append(prob)
                all_face_predictions.append(pred)
                all_face_probabilities.append(prob)
                total_faces_detected += 1
            
            # Store frame results
            frame_results.append({
                'frame_index': i,
                'faces_detected': len(faces),
                'face_predictions': frame_face_predictions,
                'face_probabilities': frame_face_probabilities,
                'frame_avg_fake_prob': np.mean(frame_face_probabilities),
                'frame_prediction': 'FAKE' if np.mean(frame_face_probabilities) > threshold else 'REAL'
            })
            
            if (i + 1) % 10 == 0:
                print(f"Analyzed {i + 1}/{len(frames)} frames, found {total_faces_detected} faces so far")
        
        if not all_face_predictions:
            return {"error": "No faces detected in any frame"}
        
        # Aggregate predictions
        results = self._aggregate_face_predictions(
            all_face_predictions, all_face_probabilities, 
            aggregation_method, threshold
        )
        
        # Add metadata
        results.update({
            'video_path': video_path,
            'total_frames_extracted': len(frames),
            'frames_with_faces': frames_with_faces,
            'total_faces_detected': total_faces_detected,
            'avg_faces_per_frame': total_faces_detected / frames_with_faces if frames_with_faces > 0 else 0,
            'sampling_method': sampling_method,
            'aggregation_method': aggregation_method,
            'threshold': threshold,
            'frame_results': frame_results,
            'all_face_predictions': all_face_predictions,
            'all_face_probabilities': all_face_probabilities
        })
        
        return results
    
    def _aggregate_face_predictions(self, predictions, probabilities, method, threshold):
        """Aggregate face-level predictions into video-level prediction"""
        
        fake_count = sum(predictions)
        real_count = len(predictions) - fake_count
        avg_fake_prob = np.mean(probabilities)
        max_fake_prob = np.max(probabilities)
        min_fake_prob = np.min(probabilities)
        std_fake_prob = np.std(probabilities)
        
        if method == 'average':
            final_prediction = 'FAKE' if avg_fake_prob > threshold else 'REAL'
            confidence = avg_fake_prob if avg_fake_prob > threshold else 1 - avg_fake_prob
            
        elif method == 'majority':
            final_prediction = 'FAKE' if fake_count > real_count else 'REAL'
            confidence = max(fake_count, real_count) / len(predictions)
            
        elif method == 'max':
            final_prediction = 'FAKE' if max_fake_prob > threshold else 'REAL'
            confidence = max_fake_prob if max_fake_prob > threshold else 1 - max_fake_prob
            
        elif method == 'threshold_count':
            high_fake_count = sum(1 for p in probabilities if p > threshold)
            final_prediction = 'FAKE' if high_fake_count > len(probabilities) // 2 else 'REAL'
            confidence = high_fake_count / len(probabilities)
            
        elif method == 'weighted_average':
            # Weight by confidence (distance from 0.5)
            weights = [abs(p - 0.5) for p in probabilities]
            if sum(weights) > 0:
                weighted_avg = np.average(probabilities, weights=weights)
                final_prediction = 'FAKE' if weighted_avg > threshold else 'REAL'
                confidence = weighted_avg if weighted_avg > threshold else 1 - weighted_avg
            else:
                final_prediction = 'REAL'
                confidence = 0.5
                
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        return {
            'prediction': final_prediction,
            'confidence': confidence,
            'average_fake_probability': avg_fake_prob,
            'max_fake_probability': max_fake_prob,
            'min_fake_probability': min_fake_prob,
            'std_fake_probability': std_fake_prob,
            'fake_faces': fake_count,
            'real_faces': real_count,
            'fake_face_percentage': fake_count / len(predictions) * 100
        }
    
    def analyze_batch_videos(self, video_dir, output_file='face_analysis_results.txt', **kwargs):
        """Analyze multiple videos in a directory"""
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        video_files = []
        
        for file in os.listdir(video_dir):
            if any(file.lower().endswith(ext) for ext in video_extensions):
                video_files.append(os.path.join(video_dir, file))
        
        if not video_files:
            print(f"No video files found in {video_dir}")
            return []
        
        print(f"Found {len(video_files)} videos to analyze")
        
        results = []
        with open(output_file, 'w') as f:
            f.write("Face-Based Video Analysis Results\n")
            f.write("=" * 50 + "\n\n")
            
            for i, video_path in enumerate(video_files):
                print(f"\n[{i+1}/{len(video_files)}] Processing: {os.path.basename(video_path)}")
                
                try:
                    result = self.predict_video(video_path, **kwargs)
                    
                    if 'error' in result:
                        print(f"Error: {result['error']}")
                        f.write(f"Video: {os.path.basename(video_path)}\n")
                        f.write(f"Error: {result['error']}\n")
                        f.write("-" * 30 + "\n\n")
                        continue
                    
                    results.append(result)
                    
                    # Write detailed results to file
                    f.write(f"Video: {os.path.basename(video_path)}\n")
                    f.write(f"Prediction: {result['prediction']}\n")
                    f.write(f"Confidence: {result['confidence']:.4f}\n")
                    f.write(f"Average Fake Probability: {result['average_fake_probability']:.4f}\n")
                    f.write(f"Total Faces Analyzed: {result['total_faces_detected']}\n")
                    f.write(f"Frames with Faces: {result['frames_with_faces']}/{result['total_frames_extracted']}\n")
                    f.write(f"Avg Faces per Frame: {result['avg_faces_per_frame']:.1f}\n")
                    f.write(f"Fake Faces: {result['fake_faces']}/{result['total_faces_detected']} ({result['fake_face_percentage']:.1f}%)\n")
                    f.write("-" * 30 + "\n\n")
                    
                    # Print summary
                    print(f"Result: {result['prediction']} (confidence: {result['confidence']:.4f})")
                    print(f"Faces analyzed: {result['total_faces_detected']} from {result['frames_with_faces']} frames")
                    
                except Exception as e:
                    print(f"Error processing {video_path}: {str(e)}")
                    f.write(f"Video: {os.path.basename(video_path)}\n")
                    f.write(f"Error: {str(e)}\n")
                    f.write("-" * 30 + "\n\n")
        
        print(f"\nResults saved to {output_file}")
        return results
    
    def visualize_face_analysis(self, results, save_path=None):
        """Visualize the face-by-face analysis results"""
        if 'all_face_probabilities' not in results:
            print("No face-level data available for visualization")
            return
        
        probabilities = results['all_face_probabilities']
        predictions = results['all_face_predictions']
        
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Face probabilities scatter
        plt.subplot(2, 2, 1)
        face_nums = list(range(1, len(probabilities) + 1))
        colors = ['red' if p == 1 else 'blue' for p in predictions]
        
        plt.scatter(face_nums, probabilities, c=colors, alpha=0.7, s=30)
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        plt.xlabel('Face Number')
        plt.ylabel('Fake Probability')
        plt.title(f'Face Analysis: {os.path.basename(results["video_path"])}')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Histogram of probabilities
        plt.subplot(2, 2, 2)
        plt.hist(probabilities, bins=20, alpha=0.7, color='purple', edgecolor='black')
        plt.axvline(x=0.5, color='gray', linestyle='--', alpha=0.7)
        plt.axvline(x=results['average_fake_probability'], color='red', linestyle='-', alpha=0.7)
        plt.xlabel('Fake Probability')
        plt.ylabel('Number of Faces')
        plt.title('Distribution of Face Fake Probabilities')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Frame-level analysis
        plt.subplot(2, 2, 3)
        frame_results = results['frame_results']
        frame_indices = [fr['frame_index'] for fr in frame_results]
        frame_avg_probs = [fr['frame_avg_fake_prob'] for fr in frame_results]
        frame_face_counts = [fr['faces_detected'] for fr in frame_results]
        
        plt.scatter(frame_indices, frame_avg_probs, c=frame_face_counts, 
                   cmap='viridis', alpha=0.7, s=50)
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        plt.xlabel('Frame Index')
        plt.ylabel('Average Fake Probability')
        plt.title('Frame-level Analysis (Color = Face Count)')
        plt.colorbar(label='Faces Detected')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Summary statistics
        plt.subplot(2, 2, 4)
        stats = [
            f"Total Faces: {results['total_faces_detected']}",
            f"Frames with Faces: {results['frames_with_faces']}",
            f"Avg Faces/Frame: {results['avg_faces_per_frame']:.1f}",
            f"Fake Faces: {results['fake_faces']} ({results['fake_face_percentage']:.1f}%)",
            f"Prediction: {results['prediction']}",
            f"Confidence: {results['confidence']:.3f}",
            f"Avg Fake Prob: {results['average_fake_probability']:.3f}",
            f"Std Fake Prob: {results['std_fake_probability']:.3f}"
        ]
        
        plt.text(0.1, 0.9, '\n'.join(stats), transform=plt.gca().transAxes, 
                verticalalignment='top', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        plt.axis('off')
        plt.title('Analysis Summary')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()

def setup_face_detector_files():
    """Download required files for OpenCV face detector"""
    import urllib.request
    
    files_to_download = [
        {
            'url': 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180205_fp16/opencv_face_detector_uint8.pb',
            'filename': 'opencv_face_detector_uint8.pb'
        },
        {
            'url': 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/opencv_face_detector.pbtxt',
            'filename': 'opencv_face_detector.pbtxt'
        }
    ]
    
    for file_info in files_to_download:
        if not os.path.exists(file_info['filename']):
            print(f"Downloading {file_info['filename']}...")
            urllib.request.urlretrieve(file_info['url'], file_info['filename'])
            print(f"Downloaded {file_info['filename']}")

    if args.video:
        # Single video analysis
        results = detector.predict_video(
            video_path=args.video,
            max_frames=args.max_frames,
            sampling_method=args.sampling,
            aggregation_method=args.aggregation,
            threshold=args.threshold,
            min_faces_per_frame=args.min_faces
        )
        
        if 'error' in results:
            print(f"Error: {results['error']}")
        else:
            print(f"Prediction: {results['prediction']}")
            print(f"Confidence: {results['confidence']:.4f}")
            print(f"Average Fake Probability: {results['average_fake_probability']:.4f}")
            print(f"Total Faces Analyzed: {results['total_faces_detected']}")
            print(f"Fake Faces: {results['fake_faces']} ({results['fake_face_percentage']:.1f}%)")
        
    elif args.directory:
        # Batch analysis
        detector.analyze_batch_videos(
            video_dir=args.directory,
            output_file=args.output,
            max_frames=args.max_frames,
            sampling_method=args.sampling,
            aggregation_method=args.aggregation,
            threshold=args.threshold,
            min_faces_per_frame=args.min_faces
        )
    
    else:
        print("Please specify either --video or --directory")

def main():
    """Example usage of the face-based video deepfake detector"""
    
    # Setup face detector files (if using OpenCV DNN)
    try:
        setup_face_detector_files()
    except Exception as e:
        print(f"Could not download face detector files: {e}")
        print("Will use Haar cascade as fallback")
    
    # Initialize detector
    model_path = 'efficientnet_b0_deepfake_model.pth'  # Path to your trained model
    
    # Try different face detectors in order of preference
    face_detectors = ['opencv', 'dlib', 'haar']
    detector = None
    
    for detector_type in face_detectors:
        try:
            detector = VideoDeepfakeDetector(model_path, device='cuda', 
                                           face_detector_type=detector_type)
            print(f"Successfully initialized with {detector_type} face detector")
            break
        except Exception as e:
            print(f"Failed to initialize {detector_type} detector: {e}")
            continue
    
    if detector is None:
        print("Could not initialize any face detector")
        return
    
    # Example 1: Analyze a single video
    video_path = 'test_video.mp4'
    
    if os.path.exists(video_path):
        results = detector.predict_video(
            video_path=video_path,
            max_frames=50,
            sampling_method='uniform',
            aggregation_method='weighted_average',
            threshold=0.5,
            min_faces_per_frame=1
        )
        
        if 'error' in results:
            print(f"Error: {results['error']}")
        else:
            print(f"\n=== FINAL RESULTS ===")
            print(f"Video: {os.path.basename(video_path)}")
            print(f"Prediction: {results['prediction']}")
            print(f"Confidence: {results['confidence']:.4f}")
            print(f"Average Fake Probability: {results['average_fake_probability']:.4f}")
            print(f"Total Faces Analyzed: {results['total_faces_detected']}")
            print(f"Frames with Faces: {results['frames_with_faces']}/{results['total_frames_extracted']}")
            print(f"Fake Faces: {results['fake_faces']} ({results['fake_face_percentage']:.1f}%)")
            
            # Visualize results
            detector.visualize_face_analysis(results, 'face_analysis.png')

def cli():
    """Command line interface for face-based video deepfake detection"""
    parser = argparse.ArgumentParser(description='Face-based Video Deepfake Detection')
    parser.add_argument('--model', required=True, help='Path to trained model (.pth file)')
    parser.add_argument('--video', help='Path to single video file')
    parser.add_argument('--directory', help='Path to directory containing videos')
    parser.add_argument('--output', default='face_results.txt', help='Output file for results')
    parser.add_argument('--max_frames', type=int, default=30, help='Maximum frames to analyze')
    parser.add_argument('--sampling', choices=['uniform', 'random'], default='uniform')
    parser.add_argument('--aggregation', choices=['average', 'majority', 'max', 'threshold_count', 'weighted_average'], 
                       default='weighted_average')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--face_detector', choices=['opencv', 'dlib', 'mtcnn', 'haar'], 
                       default='opencv', help='Face detection method')
    parser.add_argument('--min_faces', type=int, default=1, help='Minimum faces per frame')
    
    args = parser.parse_args()
    
    # Setup face detector files if needed
    if args.face_detector == 'opencv':
        try:
            setup_face_detector_files()
        except:
            print("Could not setup OpenCV face detector, using Haar cascade")
            args.face_detector = 'haar'
    
    # Initialize detector
    detector = VideoDeepfakeDetector(args.model, device=args.device, 
                                   face_detector_type=args.face_detector)