import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GATConv, global_mean_pool
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

class GATModel(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_heads):
        super(GATModel, self).__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=num_heads, concat=True, dropout = 0.6)
        self.conv2 = GATConv(hidden_channels * num_heads, out_channels, heads=1, concat=False, dropout = 0.6)
        self.graph_classifier = torch.nn.Linear(out_channels, 2)  # Output layer for 2 classes

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)

        # Global mean pooling to get a single graph representation
        x = global_mean_pool(x, data.batch)  

        return self.graph_classifier(x)  # Apply classifier to the aggregated graph representation

# Preprocessing start#
def load_data(csv_file):
    # Load dataset from a CSV file
    df = pd.read_csv(csv_file)
    
    # Encode the labels
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(df['Label'].tolist())
    
    return df['Text'].tolist(), labels

def preprocess_text(text):
    # Preprocess the text (tokenization, lowercasing, etc.)
    tokens = text.lower().split()  # Tokenize by splitting on whitespace
    return tokens

def create_graph(tokens, label):
    # Create a graph from the tokens
    num_tokens = len(tokens)
    
    # Example: Dummy embeddings for each token (you can replace this with actual embeddings)
    x = torch.rand(num_tokens, 64)  # 64 is the embedding size

    # Create edges (full connectivity for simplicity)
    edge_index = []
    for i in range(num_tokens):
        for j in range(num_tokens):
            if i != j:  # Exclude self-loops
                edge_index.append([i, j])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    # Create the PyTorch Geometric Data object
    data = Data(x=x, edge_index=edge_index, y=torch.tensor([label]))  # Store label for the entire graph
    return data

def preprocess_dataset(csv_files, test_size=0.2):
    train_graphs = []
    test_graphs = []

    for csv_file in csv_files:
        texts, labels = load_data(csv_file)
        graphs = []

        for text, label in zip(texts, labels):
            tokens = preprocess_text(text)
            graph = create_graph(tokens, label)
            graphs.append(graph)

        # Split the dataset into training and testing sets
        train_graphs_temp, test_graphs_temp = train_test_split(graphs, test_size=test_size, random_state=42)
        train_graphs.extend(train_graphs_temp)
        test_graphs.extend(test_graphs_temp)

    return train_graphs, test_graphs
# Preprocessing end #

def train(model, data_loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for data in data_loader:
        optimizer.zero_grad()  # Clear gradients
        out = model(data)  # Forward pass

        # Compute loss; `data.y` should be of shape [batch_size]
        loss = criterion(out, data.y.view(-1))  # Ensure the dimensions match
        total_loss += loss.item()
        loss.backward()  # Backward pass
        optimizer.step()  # Update parameters

    return total_loss / len(data_loader)  # Return average loss

def test(model, data_loader, criterion):
    model.eval()  # Set model to evaluation mode
    total_loss = 0
    total_accuracy = 0

    with torch.no_grad():  # Disable gradient tracking
        for data in data_loader:
            out = model(data)  # Forward pass

            # Compute loss
            loss = criterion(out, data.y.view(-1))  # Ensure the dimensions match
            total_loss += loss.item()

            # Get predicted labels
            preds = out.argmax(dim=1)  # Predicted classes

            # Actual labels for the graph
            actuals = data.y.view(-1)  # Ensure it's in the right shape

            # Print predicted vs actual labels
            print(f'Predicted: {preds.tolist()}, Actual: {actuals.tolist()}')

            # Calculate accuracy
            accuracy = (preds == actuals).float().mean().item()
            total_accuracy += accuracy

    avg_loss = total_loss / len(data_loader)
    avg_accuracy = total_accuracy / len(data_loader)

    return avg_loss, avg_accuracy


if __name__ == "__main__":
    
    csv_files = [
        'C:/Users/trini/Downloads/Education.csv',
        'C:/Users/trini/Downloads/Finance.csv',
        'C:/Users/trini/Downloads/Politics.csv',
        'C:/Users/trini/Downloads/Sports.csv'
    ]
    train_graphs, test_graphs = preprocess_dataset(csv_files)

    train_loader = DataLoader(train_graphs, batch_size=8, shuffle=True)  
    test_loader = DataLoader(test_graphs, batch_size=1, shuffle=False)

    # Initialize model, optimizer, and loss function
    in_channels = 64  # Should match your embedding size
    hidden_channels = 64
    out_channels = 32
    num_heads = 8
    model = GATModel(in_channels, hidden_channels, out_channels, num_heads)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(100):  # Number of training epochs
        loss = train(model, train_loader, optimizer, criterion) # Average loss
        print(f'Epoch {epoch}, Loss: {loss}')

    # Testing loop
    test_loss, accuracy = test(model, test_loader, criterion)
    print(f'Test Loss: {test_loss}, Test Accuracy: {accuracy}')
