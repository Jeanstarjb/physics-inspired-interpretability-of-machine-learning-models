import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def compute_loss_landscape(model, criterion, data, labels, perturbation_scale=0.1, num_samples=100):
    """
    Compute the loss landscape by perturbing the weights and evaluating the loss.
    """
    original_weights = [param.clone() for param in model.parameters()]
    loss_values = []
    perturbations = []
    
    for _ in range(num_samples):
        perturbation = [torch.randn_like(param) * perturbation_scale for param in model.parameters()]
        perturbations.append(perturbation)
        
        # Apply perturbation
        with torch.no_grad():
            for param, pert in zip(model.parameters(), perturbation):
                param.add_(pert)
        
        # Compute loss
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss_values.append(loss.item())
        
        # Restore original weights
        with torch.no_grad():
            for param, orig in zip(model.parameters(), original_weights):
                param.copy_(orig)
    
    return np.array(loss_values), perturbations

def identify_conserved_weights(loss_values, perturbations, threshold=0.1):
    """
    Identify conserved weights by analyzing the loss landscape.
    """
    conserved_weights = []
    for i in range(len(perturbations[0])):
        weight_impact = np.array([torch.norm(pert[i]).item() for pert in perturbations])
        correlation = np.corrcoef(weight_impact, loss_values)[0, 1]
        if abs(correlation) < threshold:
            conserved_weights.append(i)
    return conserved_weights

if __name__ == '__main__':
    # Dummy data
    input_dim = 10
    hidden_dim = 5
    output_dim = 2
    num_samples = 100
    batch_size = 32
    
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Generate synthetic data
    data = torch.randn(batch_size, input_dim)
    labels = torch.randint(0, output_dim, (batch_size,))
    
    # Define model, loss, and optimizer
    model = SimpleMLP(input_dim, hidden_dim, output_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    
    # Train the model (dummy training loop)
    for epoch in range(10):
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    
    # Compute loss landscape
    loss_values, perturbations = compute_loss_landscape(model, criterion, data, labels)
    
    # Identify conserved weights
    conserved_weights = identify_conserved_weights(loss_values, perturbations)
    
    print("Conserved weights (indices):", conserved_weights)