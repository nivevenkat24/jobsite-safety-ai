# 🏗️ Construction Site Safety Detection Portal

An AI-powered construction safety monitoring system that uses YOLOv8 object detection to identify Personal Protective Equipment (PPE) compliance in real-time.

## 🎯 Features

- **Real-time PPE Detection**: Detects hardhats, safety vests, masks, and violations
- **Visual Compliance Alerts**: Color-coded warnings for safety violations
- **Confidence Scores**: Shows detection confidence for each object
- **Interactive Web Interface**: Beautiful Streamlit UI for easy image upload and analysis
- **Detailed Results**: Comprehensive detection summary with counts and statistics

## 🚀 Live Demo

**Try it here:** [YOUR_DEPLOYED_URL]

## 📊 What It Detects

### Safety Compliance ✅
- Hardhat
- Safety Vest
- Mask

### Safety Violations ⚠️
- NO-Hardhat
- NO-Safety Vest
- NO-Mask

### Other Objects
- Person
- Safety Cone
- Machinery
- Vehicle

## 🛠️ Technology Stack

- **Model**: YOLOv8n (Ultralytics)
- **Framework**: Streamlit
- **Training**: 100 epochs on Construction Site Safety Dataset
- **Backend**: Python, OpenCV, Pillow
- **Dataset**: [Construction Site Safety Image Dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)

## 💻 Local Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. Clone the repository:
```bash
git clone YOUR_REPO_URL
cd jobsite-safety-ai
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

4. Open your browser to `http://localhost:8501`

## 📖 How to Use

1. Open the application
2. Click "Browse files" and select a construction site image
3. Click "🔍 Analyze Safety Equipment"
4. View the detection results with bounding boxes and safety compliance summary

## 🎓 Model Training

The YOLOv8 model was trained on the Construction Site Safety Image Dataset with:
- **Architecture**: YOLOv8n (nano - optimized for speed)
- **Epochs**: 100
- **Image Size**: 640x640
- **Classes**: 10 (Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle)

## 📁 Project Structure

```
jobsite-safety-ai/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── results_yolov8n_100e/          # Training results
│   └── kaggle/working/runs/detect/train/weights/
│       └── best.pt                # Trained model weights
├── css-data/                      # Dataset (train/test/valid)
└── .streamlit/
    └── config.toml                # Streamlit configuration
```

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Dataset: [Roboflow Construction Site Safety Dataset on Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)
- Model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Built with: [Google DeepMind's Antigravity](https://deepmind.google/technologies/gemini/antigravity/) AI coding agent

## 📧 Contact

Questions? Feel free to reach out or open an issue!

---

**⭐ If you found this project helpful, please give it a star!**
