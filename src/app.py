from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import tempfile
import json
from werkzeug.utils import secure_filename
import traceback

# Import your existing video detector
from video_detector import VideoDeepfakeDetector

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Configuration
UPLOAD_FOLDER = 'temp_uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize your detector (update with your model path)
MODEL_PATH = 'efficientnet_b0_deepfake_model.pth'  # Update this path
detector = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def init_detector():
    """Initialize the detector when the app starts"""
    global detector
    try:
        if os.path.exists(MODEL_PATH):
            detector = VideoDeepfakeDetector(MODEL_PATH, device='cuda')
            print(f"✅ Model loaded successfully from {MODEL_PATH}")
        else:
            print(f"❌ Model file not found: {MODEL_PATH}")
            print("Please update MODEL_PATH in app.py with the correct path to your model")
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        print("Make sure you have the required dependencies and correct model path")

@app.route('/')
def serve_frontend():
    """Serve the HTML frontend"""
    return send_from_directory('.', 'index.html')

@app.route('/health')
def health_check():
    """Check if the service is running and model is loaded"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector is not None,
        'model_path': MODEL_PATH
    })

@app.route('/analyze', methods=['POST'])
def analyze_video():
    """Analyze uploaded video for deepfake detection"""
    try:
        # Check if model is loaded
        if detector is None:
            return jsonify({
                'error': 'Model not loaded. Please check server logs.',
                'details': f'Model path: {MODEL_PATH}'
            }), 500

        # Check if file is present
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400

        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed. Please upload: ' + ', '.join(ALLOWED_EXTENSIONS)}), 400

        # Get analysis settings from form data
        max_frames = int(request.form.get('maxFrames', 30))
        sampling_method = request.form.get('samplingMethod', 'uniform')
        aggregation_method = request.form.get('aggregationMethod', 'average')
        threshold = float(request.form.get('threshold', 0.5))

        # Validate settings
        if not 5 <= max_frames <= 100:
            return jsonify({'error': 'Max frames must be between 5 and 100'}), 400
        
        if sampling_method not in ['uniform', 'random']:
            return jsonify({'error': 'Invalid sampling method'}), 400
            
        if aggregation_method not in ['average', 'majority', 'max', 'threshold_count']:
            return jsonify({'error': 'Invalid aggregation method'}), 400
            
        if not 0.1 <= threshold <= 0.9:
            return jsonify({'error': 'Threshold must be between 0.1 and 0.9'}), 400

        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(UPLOAD_FOLDER, f"temp_{filename}")
        file.save(temp_path)

        try:
            # Analyze video using your existing detector
            print(f"🔍 Analyzing video: {filename}")
            print(f"Settings: frames={max_frames}, sampling={sampling_method}, aggregation={aggregation_method}, threshold={threshold}")
            
            results = detector.predict_video(
                video_path=temp_path,
                max_frames=max_frames,
                sampling_method=sampling_method,
                aggregation_method=aggregation_method,
                threshold=threshold
            )

            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)

            # Format results for frontend
            formatted_results = {
                'prediction': results['prediction'],
                'confidence': float(results['confidence']),
                'average_fake_probability': float(results['average_fake_probability']),
                'max_fake_probability': float(results['max_fake_probability']),
                'min_fake_probability': float(results['min_fake_probability']),
                'total_frames_analyzed': int(results['total_frames_analyzed']),
                'fake_frames': int(results['fake_frames']),
                'real_frames': int(results['real_frames']),
                'fake_frame_percentage': float(results['fake_frame_percentage']),
                'frame_probabilities': [float(p) for p in results['frame_probabilities']],
                'settings': {
                    'max_frames': max_frames,
                    'sampling_method': sampling_method,
                    'aggregation_method': aggregation_method,
                    'threshold': threshold
                },
                'video_info': {
                    'filename': filename,
                    'size_mb': round(file.content_length / (1024 * 1024), 2) if file.content_length else 'Unknown'
                }
            }

            print(f"✅ Analysis complete: {results['prediction']} (confidence: {results['confidence']:.3f})")
            return jsonify(formatted_results)

        except Exception as analysis_error:
            # Clean up temporary file in case of error
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            print(f"❌ Analysis error: {str(analysis_error)}")
            return jsonify({
                'error': 'Error during video analysis',
                'details': str(analysis_error)
            }), 500

    except Exception as e:
        print(f"❌ Server error: {str(e)}")
        print(traceback.format_exc())
        return jsonify({
            'error': 'Server error occurred',
            'details': str(e)
        }), 500

@app.route('/cleanup')
def cleanup_temp_files():
    """Clean up temporary files (optional utility endpoint)"""
    try:
        files_removed = 0
        for filename in os.listdir(UPLOAD_FOLDER):
            if filename.startswith('temp_'):
                file_path = os.path.join(UPLOAD_FOLDER, filename)
                os.remove(file_path)
                files_removed += 1
        
        return jsonify({
            'message': f'Cleaned up {files_removed} temporary files'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Deepfake Detection Server...")
    print(f"📁 Upload folder: {UPLOAD_FOLDER}")
    print(f"🤖 Model path: {MODEL_PATH}")
    
    # Initialize the detector
    init_detector()
    
    if detector is None:
        print("⚠️  Warning: Model not loaded. Server will start but analysis will fail.")
        print("Please ensure your model file exists and update MODEL_PATH in app.py")
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)