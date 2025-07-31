import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0
import cv2
import numpy as np
from PIL import Image
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import matplotlib.pyplot as plt

# 1. Custom Dataset Class
class DeepfakeDataset(Dataset):
    def __init__(self, data_dir, transform=None, split='train'):
        """
        data_dir structure:
        data_dir/
        ├── real/
        │   ├── frame1.jpg
        │   ├── frame2.jpg
        └── fake/
            ├── frame1.jpg
            ├── frame2.jpg
        """
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        
        # Load real samples (label = 0)
        real_dir = os.path.join(data_dir, 'real')
        if os.path.exists(real_dir):
            for img_file in os.listdir(real_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(real_dir, img_file), 0))
        
        # Load fake samples (label = 1)
        fake_dir = os.path.join(data_dir, 'fake')
        if os.path.exists(fake_dir):
            for img_file in os.listdir(fake_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(fake_dir, img_file), 1))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

# 2. Modified EfficientNet Model (Memory Optimized)
class EfficientNetDeepfake(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetDeepfake, self).__init__()
        
        # Use smaller EfficientNet-B0 instead of B4 for memory efficiency
        from torchvision.models import efficientnet_b0
        self.backbone = efficientnet_b0(pretrained=pretrained)
        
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

# 3. Data Transforms
def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),  # EfficientNet input size
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

# 4. Training Function (Memory Optimized)
def train_model(model, train_loader, val_loader, num_epochs=5, device='cuda'):
    # Loss and optimizer with higher learning rate for faster convergence
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)  # Higher LR
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)  # Faster decay
    
    # Training history
    train_losses = []
    val_losses = []
    val_accuracies = []
    
    best_val_acc = 0.0
    best_model_state = None
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Clear cache and show progress less frequently for speed
            if batch_idx % 200 == 0:  # Less frequent updates
                torch.cuda.empty_cache()
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        # Calculate metrics
        epoch_train_loss = running_loss / len(train_loader)
        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = 100 * correct / total
        
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_acc)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.2f}%')
        
        # Save best model
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()
        
        scheduler.step()
        
        # Clear cache after each epoch
        torch.cuda.empty_cache()
        print('-' * 60)
    
    # Load best model
    model.load_state_dict(best_model_state)
    return model, train_losses, val_losses, val_accuracies

# 5. Evaluation Function
def evaluate_model(model, test_loader, device='cuda'):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probabilities[:, 1].cpu().numpy())  # Probability of fake class
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary')
    auc_score = roc_auc_score(all_labels, all_probs)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"AUC-ROC: {auc_score:.4f}")
    
    return accuracy, precision, recall, f1, auc_score

# 6. Data Splitting Function
def split_data(data_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    """Split data into train/val/test sets while maintaining balance"""
    from sklearn.model_selection import train_test_split
    import shutil
    
    # Create output directories
    splits = ['train', 'val', 'test']
    for split in splits:
        for class_name in ['real', 'fake']:
            os.makedirs(f'data/splits/{split}/{class_name}', exist_ok=True)
    
    # Process each class
    for class_name in ['real', 'fake']:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            continue
            
        # Get all image files
        images = [f for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Split data
        train_imgs, temp_imgs = train_test_split(images, test_size=(val_ratio + test_ratio), random_state=42)
        val_imgs, test_imgs = train_test_split(temp_imgs, test_size=test_ratio/(val_ratio + test_ratio), random_state=42)
        
        print(f"{class_name.upper()} - Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")
        
        # Copy files to respective directories
        for img in train_imgs:
            shutil.copy2(os.path.join(class_dir, img), f'data/splits/train/{class_name}/{img}')
        for img in val_imgs:
            shutil.copy2(os.path.join(class_dir, img), f'data/splits/val/{class_name}/{img}')
        for img in test_imgs:
            shutil.copy2(os.path.join(class_dir, img), f'data/splits/test/{class_name}/{img}')

# 7. Main Training Script
def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Your data paths
    base_data_dir = 'data/faces'
    
    # Check if splits already exist, if not create them
    if not os.path.exists('data/splits'):
        print("Creating train/val/test splits...")
        split_data(base_data_dir)
        print("Data splits created successfully!")
    
    # Data paths after splitting
    train_data_dir = 'data/splits/train'
    val_data_dir = 'data/splits/val'
    test_data_dir = 'data/splits/test'
    
    # Get transforms
    train_transform, val_transform = get_transforms()
    
    # Create datasets
    train_dataset = DeepfakeDataset(train_data_dir, transform=train_transform)
    val_dataset = DeepfakeDataset(val_data_dir, transform=val_transform)
    test_dataset = DeepfakeDataset(test_data_dir, transform=val_transform)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Create data loaders with smaller batch size for limited GPU memory
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2)
    
    # Create model
    model = EfficientNetDeepfake(num_classes=2, pretrained=True)
    model = model.to(device)
    
    # Train model with reduced epochs for faster training
    print("Starting training...")
    trained_model, train_losses, val_losses, val_accuracies = train_model(
        model, train_loader, val_loader, num_epochs=5, device=device
    )
    
    # Save model
    torch.save(trained_model.state_dict(), 'efficientnet_b0_deepfake_model.pth')
    print("Model saved as 'efficientnet_b0_deepfake_model.pth'")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    evaluate_model(trained_model, test_loader, device)
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Validation Accuracy')
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.show()

if __name__ == "__main__":
    main()

# 8. Inference Function for New Images
def predict_single_image(model_path, image_path, device='cuda'):
    """Predict if a single image is real or fake"""
    
    # Load model
    model = EfficientNetDeepfake(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(model_path))
    model = model.to(device)
    model.eval()
    
    # Prepare image
    _, val_transform = get_transforms()
    image = Image.open(image_path).convert('RGB')
    image_tensor = val_transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        _, predicted = torch.max(output, 1)
        
        fake_prob = probabilities[0][1].item()
        prediction = "FAKE" if predicted.item() == 1 else "REAL"
        
    print(f"Prediction: {prediction}")
    print(f"Fake probability: {fake_prob:.4f}")
    
    return prediction, fake_prob