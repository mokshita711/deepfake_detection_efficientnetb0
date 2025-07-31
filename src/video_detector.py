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

# Your existing model class (copy from your training code)
class EfficientNetDeepfake(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetDeepfake, self).__init__()
        
        # Use smaller EfficientNet-B0 instead of B4 for memory efficiency
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        if pretrained:
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        else:
            self.backbone = efficientnet_b0(weights=None)
        
        # Get the number of features from the classifier
        in_features = self.backbone.classifier[1].in_features
        
        # Replace with custom classifier (smaller)
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),  # Smaller layer
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class VideoDeepfakeDetector:
    def __init__(self, model_path, device='cuda'):
        """
        Initialize the video deepfake detector
        
        Args:
            model_path: Path to the trained model (.pth file)
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load the trained model
        self.model = EfficientNetDeepfake(num_classes=2, pretrained=False)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define transforms (same as training)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print("Model loaded successfully!")
    
    def extract_frames(self, video_path, max_frames=30, sampling_method='uniform'):
        """
        Extract frames from video
        
        Args:
            video_path: Path to the video file
            max_frames: Maximum number of frames to extract
            sampling_method: 'uniform' or 'random' sampling
        
        Returns:
            List of PIL Images
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s duration")
        
        frames = []
        
        if sampling_method == 'uniform':
            # Sample frames uniformly across the video
            if total_frames <= max_frames:
                frame_indices = list(range(total_frames))
            else:
                step = total_frames // max_frames
                frame_indices = list(range(0, total_frames, step))[:max_frames]
        
        elif sampling_method == 'random':
            # Random sampling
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
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Convert to PIL Image
                pil_image = Image.fromarray(frame_rgb)
                frames.append(pil_image)
            
            # Progress indicator
            if len(frames) % 10 == 0:
                print(f"Extracted {len(frames)} frames...")
        
        cap.release()
        print(f"Successfully extracted {len(frames)} frames")
        return frames
    
    def predict_frame(self, frame):
        """
        Predict if a single frame is fake or real
        
        Args:
            frame: PIL Image
        
        Returns:
            (prediction, fake_probability)
        """
        # Transform the frame
        frame_tensor = self.transform(frame).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(frame_tensor)
            probabilities = torch.softmax(output, dim=1)
            fake_prob = probabilities[0][1].item()
            prediction = 1 if fake_prob > 0.5 else 0  # 1 = fake, 0 = real
        
        return prediction, fake_prob
    
    def predict_video(self, video_path, max_frames=30, sampling_method='uniform', 
                     aggregation_method='average', threshold=0.5):
        """
        Predict if a video is fake or real
        
        Args:
            video_path: Path to the video file
            max_frames: Maximum number of frames to analyze
            sampling_method: 'uniform' or 'random' frame sampling
            aggregation_method: How to combine frame predictions
                              - 'average': Average of all fake probabilities
                              - 'majority': Majority vote of frame predictions
                              - 'max': Maximum fake probability
                              - 'threshold_count': Count frames above threshold
            threshold: Threshold for fake classification (0.0 to 1.0)
        
        Returns:
            Dictionary with prediction results
        """
        print(f"\n=== Analyzing Video: {os.path.basename(video_path)} ===")
        
        # Extract frames
        frames = self.extract_frames(video_path, max_frames, sampling_method)
        
        if not frames:
            return {"error": "No frames could be extracted from the video"}
        
        # Predict each frame
        print("Analyzing frames...")
        frame_predictions = []
        frame_probabilities = []
        
        for i, frame in enumerate(frames):
            pred, prob = self.predict_frame(frame)
            frame_predictions.append(pred)
            frame_probabilities.append(prob)
            
            if (i + 1) % 10 == 0:
                print(f"Analyzed {i + 1}/{len(frames)} frames")
        
        # Aggregate predictions
        results = self._aggregate_predictions(
            frame_predictions, frame_probabilities, 
            aggregation_method, threshold
        )
        
        # Add metadata
        results.update({
            'video_path': video_path,
            'total_frames_analyzed': len(frames),
            'sampling_method': sampling_method,
            'aggregation_method': aggregation_method,
            'threshold': threshold,
            'frame_predictions': frame_predictions,
            'frame_probabilities': frame_probabilities
        })
        
        return results
    
    def _aggregate_predictions(self, predictions, probabilities, method, threshold):
        """Aggregate frame-level predictions into video-level prediction"""
        
        fake_count = sum(predictions)
        real_count = len(predictions) - fake_count
        avg_fake_prob = np.mean(probabilities)
        max_fake_prob = np.max(probabilities)
        min_fake_prob = np.min(probabilities)
        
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
            
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        return {
            'prediction': final_prediction,
            'confidence': confidence,
            'average_fake_probability': avg_fake_prob,
            'max_fake_probability': max_fake_prob,
            'min_fake_probability': min_fake_prob,
            'fake_frames': fake_count,
            'real_frames': real_count,
            'fake_frame_percentage': fake_count / len(predictions) * 100
        }
    
    def analyze_batch_videos(self, video_dir, output_file='video_analysis_results.txt', **kwargs):
        """
        Analyze multiple videos in a directory
        
        Args:
            video_dir: Directory containing video files
            output_file: File to save results
            **kwargs: Additional arguments for predict_video
        """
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
            f.write("Video Analysis Results\n")
            f.write("=" * 50 + "\n\n")
            
            for i, video_path in enumerate(video_files):
                print(f"\n[{i+1}/{len(video_files)}] Processing: {os.path.basename(video_path)}")
                
                try:
                    result = self.predict_video(video_path, **kwargs)
                    results.append(result)
                    
                    # Write to file
                    f.write(f"Video: {os.path.basename(video_path)}\n")
                    f.write(f"Prediction: {result['prediction']}\n")
                    f.write(f"Confidence: {result['confidence']:.4f}\n")
                    f.write(f"Average Fake Probability: {result['average_fake_probability']:.4f}\n")
                    f.write(f"Fake Frames: {result['fake_frames']}/{result['total_frames_analyzed']} ({result['fake_frame_percentage']:.1f}%)\n")
                    f.write("-" * 30 + "\n\n")
                    
                    # Print summary
                    print(f"Result: {result['prediction']} (confidence: {result['confidence']:.4f})")
                    
                except Exception as e:
                    print(f"Error processing {video_path}: {str(e)}")
                    f.write(f"Video: {os.path.basename(video_path)}\n")
                    f.write(f"Error: {str(e)}\n")
                    f.write("-" * 30 + "\n\n")
        
        print(f"\nResults saved to {output_file}")
        return results
    
    def visualize_frame_analysis(self, results, save_path=None):
        """
        Visualize the frame-by-frame analysis results
        
        Args:
            results: Results dictionary from predict_video
            save_path: Path to save the plot (optional)
        """
        if 'frame_probabilities' not in results:
            print("No frame-level data available for visualization")
            return
        
        probabilities = results['frame_probabilities']
        predictions = results['frame_predictions']
        
        plt.figure(figsize=(12, 6))
        
        # Plot probabilities
        plt.subplot(2, 1, 1)
        frame_nums = list(range(1, len(probabilities) + 1))
        colors = ['red' if p == 1 else 'blue' for p in predictions]
        
        plt.scatter(frame_nums, probabilities, c=colors, alpha=0.7)
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        plt.xlabel('Frame Number')
        plt.ylabel('Fake Probability')
        plt.title(f'Frame-by-Frame Analysis: {os.path.basename(results["video_path"])}')
        plt.legend(['Threshold (0.5)', 'Fake Frame', 'Real Frame'])
        plt.grid(True, alpha=0.3)
        
        # Plot histogram
        plt.subplot(2, 1, 2)
        plt.hist(probabilities, bins=20, alpha=0.7, color='purple', edgecolor='black')
        plt.axvline(x=0.5, color='gray', linestyle='--', alpha=0.7)
        plt.axvline(x=results['average_fake_probability'], color='red', linestyle='-', alpha=0.7)
        plt.xlabel('Fake Probability')
        plt.ylabel('Number of Frames')
        plt.title('Distribution of Fake Probabilities')
        plt.legend(['Threshold (0.5)', 'Average Probability'])
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()


def main():
    """Example usage of the video deepfake detector"""
    
    # Initialize detector
    model_path = 'efficientnet_b0_deepfake_model.pth'  # Path to your trained model
    detector = VideoDeepfakeDetector(model_path, device='cuda')
    
    # Example 1: Analyze a single video
    video_path = 'test_real.mp4'
    
    if os.path.exists(video_path):
        results = detector.predict_video(
            video_path=video_path,
            max_frames=30,
            sampling_method='uniform',
            aggregation_method='average',
            threshold=0.5
        )
        
        print(f"\n=== FINAL RESULTS ===")
        print(f"Video: {os.path.basename(video_path)}")
        print(f"Prediction: {results['prediction']}")
        print(f"Confidence: {results['confidence']:.4f}")
        print(f"Average Fake Probability: {results['average_fake_probability']:.4f}")
        print(f"Frames Analyzed: {results['total_frames_analyzed']}")
        print(f"Fake Frames: {results['fake_frames']} ({results['fake_frame_percentage']:.1f}%)")
        
        # Visualize results
        detector.visualize_frame_analysis(results, 'frame_analysis.png')
    
    # Example 2: Analyze multiple videos in a directory
    video_directory = 'path/to/video/directory'
    
    if os.path.exists(video_directory):
        batch_results = detector.analyze_batch_videos(
            video_dir=video_directory,
            output_file='batch_analysis_results.txt',
            max_frames=20,
            aggregation_method='majority'
        )
        
        # Print summary statistics
        if batch_results:
            fake_count = sum(1 for r in batch_results if r.get('prediction') == 'FAKE')
            real_count = len(batch_results) - fake_count
            
            print(f"\n=== BATCH ANALYSIS SUMMARY ===")
            print(f"Total videos analyzed: {len(batch_results)}")
            print(f"Predicted as FAKE: {fake_count}")
            print(f"Predicted as REAL: {real_count}")


def cli():
    """Command line interface for video deepfake detection"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Video Deepfake Detection')
    parser.add_argument('--model', required=True, help='Path to trained model (.pth file)')
    parser.add_argument('--video', help='Path to single video file')
    parser.add_argument('--directory', help='Path to directory containing videos')
    parser.add_argument('--output', default='results.txt', help='Output file for results')
    parser.add_argument('--max_frames', type=int, default=30, help='Maximum frames to analyze')
    parser.add_argument('--sampling', choices=['uniform', 'random'], default='uniform', help='Frame sampling method')
    parser.add_argument('--aggregation', choices=['average', 'majority', 'max', 'threshold_count'], 
                       default='average', help='Prediction aggregation method')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = VideoDeepfakeDetector(args.model, device=args.device)
    
    if args.video:
        # Single video analysis
        results = detector.predict_video(
            video_path=args.video,
            max_frames=args.max_frames,
            sampling_method=args.sampling,
            aggregation_method=args.aggregation,
            threshold=args.threshold
        )
        
        print(f"Prediction: {results['prediction']}")
        print(f"Confidence: {results['confidence']:.4f}")
        print(f"Average Fake Probability: {results['average_fake_probability']:.4f}")
        print(f"Frames Analyzed: {results['total_frames_analyzed']}")
        print(f"Fake Frames: {results['fake_frames']} ({results['fake_frame_percentage']:.1f}%)")
        
    elif args.directory:
        # Batch analysis
        detector.analyze_batch_videos(
            video_dir=args.directory,
            output_file=args.output,
            max_frames=args.max_frames,
            sampling_method=args.sampling,
            aggregation_method=args.aggregation,
            threshold=args.threshold
        )
    
    else:
        print("Please specify either --video or --directory")
    """Command line interface for video deepfake detection"""
    parser = argparse.ArgumentParser(description='Video Deepfake Detection')
    parser.add_argument('--model', required=True, help='Path to trained model (.pth file)')
    parser.add_argument('--video', help='Path to single video file')
    parser.add_argument('--directory', help='Path to directory containing videos')
    parser.add_argument('--output', default='results.txt', help='Output file for results')
    parser.add_argument('--max_frames', type=int, default=30, help='Maximum frames to analyze')
    parser.add_argument('--sampling', choices=['uniform', 'random'], default='uniform', help='Frame sampling method')
    parser.add_argument('--aggregation', choices=['average', 'majority', 'max', 'threshold_count'], 
                       default='average', help='Prediction aggregation method')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = VideoDeepfakeDetector(args.model, device=args.device)
    
    if args.video:
        # Single video analysis
        results = detector.predict_video(
            video_path=args.video,
            max_frames=args.max_frames,
            sampling_method=args.sampling,
            aggregation_method=args.aggregation,
            threshold=args.threshold
        )
        
        print(f"Prediction: {results['prediction']}")
        print(f"Confidence: {results['confidence']:.4f}")
        
    elif args.directory:
        # Batch analysis
        detector.analyze_batch_videos(
            video_dir=args.directory,
            output_file=args.output,
            max_frames=args.max_frames,
            sampling_method=args.sampling,
            aggregation_method=args.aggregation,
            threshold=args.threshold
        )
    
    else:
        print("Please specify either --video or --directory")



if __name__ == "__main__":
    import sys
    
    # If command line arguments are provided, use CLI
    if len(sys.argv) > 1:
        cli()
    else:
        # Otherwise run the example main function
        main()


# Command line interface
