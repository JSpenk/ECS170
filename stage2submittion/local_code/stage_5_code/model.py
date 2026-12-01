import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(in_features, out_features)
        )

        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )

        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):

        support = torch.mm(x, self.weight)

        output = torch.sparse.mm(adj, support)

        return output + self.bias


class GCN(nn.Module):

    def __init__(self, n_features, n_hidden,
                 n_classes, dropout=0.5):

        super().__init__()

        self.gc1 = GraphConvolution(
            n_features, n_hidden
        )

        self.gc2 = GraphConvolution(
            n_hidden, n_classes
        )

        self.dropout = dropout

    def encode(self, x, adj):

        x = self.gc1(x, adj)
        x = F.relu(x)

        return x

    def forward(self, x, adj):

        x = self.encode(x, adj)

        x = F.dropout(
            x, self.dropout, training=self.training
        )

        x = self.gc2(x, adj)

        return x
    
if __name__ == "__main__":
    
     from Dataset_Loader_Node_Classification import Dataset_Loader

     data = Dataset_Loader("cora").load()

     x = data["graph"]["X"]
     adj = data["graph"]["utility"]["A"]
     y = data["graph"]["y"]

     model = GCN(
        n_features=x.shape[1],
        n_hidden=64,
        n_classes=len(torch.unique(y))
     )

     model.eval()

     with torch.no_grad():
        embeddings = model.encode(x, adj)
        output = model(x, adj)

     print(model)
     print("Input shape:", x.shape)
     print("Embedding shape:", embeddings.shape)
     print("Output shape:", output.shape)