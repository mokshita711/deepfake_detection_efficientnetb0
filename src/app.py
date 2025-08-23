from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import tempfile
from werkzeug.utils import secure_filename
import traceback
import logging

# Import the simplified detector
from simple_video_detector import SimpleVideoDetector

app = Flask(__name__)
CORS(app)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
UPLOAD_FOLDER = 'temp_uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
MODEL_PATH = 'efficientnet_b0_deepfake_model.pth'  # Update this path

# Create upload folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

detector = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def init_detector():
    """Initialize the detector"""
    global detector
    try:
        if os.path.exists(MODEL_PATH):
            logger.info(f"Loading model from {MODEL_PATH}")
            detector = SimpleVideoDetector(MODEL_PATH, device='cpu')  # Start with CPU for compatibility
            logger.info("✅ Model loaded successfully")
            return True
        else:
            logger.error(f"❌ Model file not found: {MODEL_PATH}")
            return False
    except Exception as e:
        logger.error(f"❌ Error loading model: {str(e)}")
        logger.error(traceback.format_exc())
        return False

@app.route('/')
def index():
    """Serve the HTML file"""
    try:
        return send_from_directory('.', 'index.html')
    except Exception as e:
        logger.error(f"Error serving index.html: {str(e)}")
        return f"Error: Could not find index.html. Make sure it's in the same directory as app.py. Error: {str(e)}", 404

@app.route('/analyze', methods=['POST'])
def analyze_video():
    """Analyze uploaded video"""
    try:
        logger.info("Starting video analysis")
        
        if detector is None:
            logger.error("Detector not initialized")
            return jsonify({'error': 'Model not loaded. Please check if the model file exists.'}), 500

        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400

        file = request.files['video']
        if file.filename == '' or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file. Please upload a video file (mp4, avi, mov, mkv, flv, wmv)'}), 400

        # Get parameters from form with defaults
        try:
            max_frames = int(request.form.get('maxFrames', 30))
            threshold = float(request.form.get('threshold', 0.5))
        except (ValueError, TypeError) as e:
            return jsonify({'error': f'Invalid parameters: {str(e)}'}), 400
        
        # Validate parameters
        if max_frames < 1 or max_frames > 100:
            return jsonify({'error': 'maxFrames must be between 1 and 100'}), 400
        if threshold < 0.1 or threshold > 0.9:
            return jsonify({'error': 'threshold must be between 0.1 and 0.9'}), 400

        # Save file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(UPLOAD_FOLDER, f"temp_{filename}")
        
        try:
            file.save(temp_path)
            logger.info(f"File saved to {temp_path}")
            
            # Check if file was saved properly
            if not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
                return jsonify({'error': 'Failed to save uploaded file'}), 500

            # Analyze video with simplified detector
            logger.info("Starting video analysis")
            results = detector.analyze_video(temp_path, max_frames, threshold)
            logger.info(f"Analysis completed: {results}")
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
                logger.info("Temporary file cleaned up")
            
            if 'error' in results:
                return jsonify({'error': results['error']}), 400
            
            # Format results to match what the HTML expects
            formatted_results = {
                'prediction': results['prediction'],
                'confidence': results['confidence'],
                'average_fake_probability': results['average_fake_probability'],
                'max_fake_probability': results['max_fake_probability'],
                'min_fake_probability': results.get('min_fake_probability', min(results['face_probabilities']) if results['face_probabilities'] else 0.0),
                'std_fake_probability': results.get('std_fake_probability', 0.0),
                'total_faces_detected': results['total_faces'],
                'frames_with_faces': results['frames_with_faces'],
                'total_frames_extracted': results['frames_analyzed'],
                'avg_faces_per_frame': results['total_faces'] / results['frames_with_faces'] if results['frames_with_faces'] > 0 else 0,
                'fake_faces': results['fake_faces'],
                'real_faces': results['total_faces'] - results['fake_faces'],
                'fake_face_percentage': (results['fake_faces'] / results['total_faces'] * 100) if results['total_faces'] > 0 else 0,
                'face_probabilities': results['face_probabilities'],
                'frame_results': [
                    {
                        'frame_index': i,
                        'frame_avg_fake_prob': prob,
                        'faces_detected': 1,  # Simplified - we don't track individual frame face counts
                        'frame_prediction': 'FAKE' if prob > threshold else 'REAL'
                    } for i, prob in enumerate(results['face_probabilities'])
                ]
            }
            
            return jsonify(formatted_results)
            
        except Exception as e:
            # Clean up on error
            if os.path.exists(temp_path):
                os.remove(temp_path)
            logger.error(f"Error during analysis: {str(e)}")
            logger.error(traceback.format_exc())
            return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/test-face-detection', methods=['POST'])
def test_face_detection():
    """Test endpoint to check face detection without full analysis"""
    try:
        if detector is None:
            return jsonify({'error': 'Model not loaded'}), 500

        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400

        file = request.files['video']
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        # Save temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(UPLOAD_FOLDER, f"test_{filename}")
        file.save(temp_path)

        try:
            # Extract just a few frames to test face detection
            frames = detector.extract_frames(temp_path, max_frames=5)
            
            face_detection_results = []
            total_faces = 0
            
            for i, frame in enumerate(frames):
                faces = detector.face_extractor.extract_faces(frame)
                face_count = len(faces)
                total_faces += face_count
                
                face_detection_results.append({
                    'frame_index': i,
                    'faces_detected': face_count,
                    'face_confidences': [1.0] * face_count  # Haar cascade doesn't provide confidence
                })

            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)

            return jsonify({
                'status': 'success',
                'total_frames_tested': len(frames),
                'total_faces_detected': total_faces,
                'avg_faces_per_frame': total_faces / len(frames) if frames else 0,
                'frame_results': face_detection_results,
                'recommendation': 'Good for analysis' if total_faces > 0 else 'No faces detected - video may not be suitable'
            })

        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            logger.error(f"Face detection test error: {str(e)}")
            return jsonify({'error': str(e)}), 500

    except Exception as e:
        logger.error(f"Test face detection error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector is not None,
        'detection_type': 'face-based',
        'model_path': MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH)
    })

if __name__ == '__main__':
    logger.info("Starting Flask application")
    logger.info("Initializing detector...")
    init_success = init_detector()
    
    if not init_success:
        logger.warning("⚠️ Model not loaded - check if model file exists")
    
    logger.info("Starting Flask server on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)