import torch
import torch.nn as nn
import torch.optim as optim
from shapes_dataset import make_dataset, NUM_CLASSES, IMG_SIZE
 
 
# ---------------------------------------------------------------------
# 1. THE MODEL
# ---------------------------------------------------------------------
class ShapeCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
 
        # Conv layer 1: 3 input channels (RGB) -> 16 output channels.
        # Each output channel is a learned filter looking for some
        # pattern (e.g. an edge in some direction).
        # padding=1 keeps spatial size the same (32x32 -> 32x32).
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16,
                                kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2)  # halves spatial size
 
        # Conv layer 2: 16 -> 32 channels. Deeper layers combine the
        # simple patterns from layer 1 into more complex shapes.
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32,
                                kernel_size=3, padding=1)
 
        self.relu = nn.ReLU()  # non-linearity: without this, stacking
                                # conv layers would collapse into one
                                # big linear function
 
        # After conv1+pool: 32x32 -> 16x16 (16 channels)
        # After conv2+pool: 16x16 -> 8x8   (32 channels)
        flattened_size = 32 * (IMG_SIZE // 4) * (IMG_SIZE // 4)
 
        # Fully-connected "head" that maps features -> class scores
        self.fc = nn.Linear(flattened_size, num_classes)
 
    def forward(self, x):
        # x shape: (batch, 3, 32, 32)
        x = self.pool(self.relu(self.conv1(x)))   # -> (batch, 16, 16, 16)
        x = self.pool(self.relu(self.conv2(x)))   # -> (batch, 32, 8, 8)
        x = x.flatten(start_dim=1)                # -> (batch, 32*8*8)
        x = self.fc(x)                             # -> (batch, num_classes)
        return x  # raw scores ("logits"), not probabilities yet
 
 
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
 
    # ---------------------------------------------------------------
    # 2. DATA
    # ---------------------------------------------------------------
    # Generate train and validation sets. Different seeds -> different
    # random shapes, so the model can't just memorize.
    train_images, train_labels = make_dataset(2000, seed=1)
    val_images, val_labels = make_dataset(400, seed=2)
 
    train_x = torch.from_numpy(train_images).to(device)
    train_y = torch.from_numpy(train_labels).to(device)
    val_x = torch.from_numpy(val_images).to(device)
    val_y = torch.from_numpy(val_labels).to(device)
 
    # ---------------------------------------------------------------
    # 3. MODEL, LOSS, OPTIMIZER
    # ---------------------------------------------------------------
    model = ShapeCNN().to(device)
 
    # CrossEntropyLoss = softmax + negative-log-likelihood combined.
    # Standard choice for multi-class classification.
    criterion = nn.CrossEntropyLoss()
 
    # Adam: an optimizer that adapts the learning rate per-parameter.
    # A safe default vs. plain SGD when you're starting out.
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
 
    batch_size = 32
    n_train = train_x.shape[0]
    epochs = 10
 
    # ---------------------------------------------------------------
    # 4. TRAINING LOOP
    # ---------------------------------------------------------------
    for epoch in range(epochs):
        model.train()  # enables training-mode behavior (matters once
                        # you add dropout/batchnorm later)
        permutation = torch.randperm(n_train)
        total_loss = 0.0
 
        for i in range(0, n_train, batch_size):
            idx = permutation[i:i + batch_size]
            batch_x, batch_y = train_x[idx], train_y[idx]
 
            optimizer.zero_grad()          # clear old gradients
            outputs = model(batch_x)       # forward pass
            loss = criterion(outputs, batch_y)
            loss.backward()                # autograd computes all gradients
            optimizer.step()               # update weights using those gradients
 
            total_loss += loss.item() * batch_x.size(0)
 
        avg_train_loss = total_loss / n_train
 
        # ---- validation (no gradient tracking needed -> saves memory) ----
        model.eval()
        with torch.no_grad():
            val_outputs = model(val_x)
            val_loss = criterion(val_outputs, val_y).item()
            val_preds = val_outputs.argmax(dim=1)
            val_acc = (val_preds == val_y).float().mean().item()
 
        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"train_loss={avg_train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | val_acc={val_acc*100:.1f}%")
 
    torch.save(model.state_dict(), "/home/claude/detection_project/shape_cnn.pt")
    print("Saved model weights to shape_cnn.pt")
    return model
 
 
if __name__ == "__main__":
    train()