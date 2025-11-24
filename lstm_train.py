import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import SCADataset
from lstm import Net

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def train(model, train_loader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (traces, labels) in enumerate(train_loader):
        traces, labels = traces.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(traces)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if (i + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}, Acc: {100.*correct/total:.2f}%")

def evaluate(model, test_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for traces, labels in test_loader:
            traces, labels = traces.to(device), labels.to(device)
            outputs = model(traces)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    acc = 100. * correct / total
    print(f"Test Loss: {test_loss/len(test_loader):.4f}, Test Acc: {acc:.2f}%")
    return acc

def main():
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0005
    EPOCHS = 50
    
    train_dataset = SCADataset("traces_train.npy", "label_train.npy")
    train_mean, train_std = train_dataset.get_normalization_stats()
    valid_dataset = SCADataset("traces_valid.npy", "label_valid.npy", mean=train_mean, std=train_std)
    test_dataset = SCADataset("traces_test.npy", "label_test.npy", mean=train_mean, std=train_std)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = Net(input_size=1, hidden_size=128, num_layers=2, num_classes=256).to(device)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode='max', factor=0.5, patience=10, verbose=True
    # )
    
    best_acc = 0.0
    for epoch in range(EPOCHS):
        train(model, train_loader, criterion, optimizer, epoch)
        val_acc = evaluate(model, valid_loader, criterion)
        
        # Step the scheduler based on validation accuracy
        # scheduler.step(val_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            
    print(f"best validation accuracy: {best_acc:.2f}%")
    
    model.load_state_dict(torch.load("best_model.pth"))
    test_acc = evaluate(model, test_loader, criterion)
    print(f"final test accuracy: {test_acc:.2f}%")

if __name__ == "__main__":
    main()
