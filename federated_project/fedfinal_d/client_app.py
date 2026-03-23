import argparse
import flwr as fl
import torch
import os
import sys
import warnings
from flwr.client import ClientApp, NumPyClient

# WARNING FIX: Suppress Flower deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="flwr")

from task import (get_model, load_data, get_weights, set_weights, train, test, DEVICE)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, data_dir, batch_size, local_epochs, lr):
        self.data_dir = data_dir
        self.local_epochs = local_epochs
        self.lr = lr
        
        print(f"Loading local data from: {data_dir}")
        try:
            self.train_loader, self.val_loader = load_data(data_dir, batch_size)
        except Exception as e:
            print(f"Error loading data: {e}")
            raise e
            
        self.model = get_model(DEVICE)

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        epochs = int(config.get("local_epochs", self.local_epochs))
        lr = float(config.get("lr", self.lr))
        
        print(f"Training for {epochs} epochs with LR {lr}...")
        loss, acc = train(self.model, self.train_loader, epochs=epochs, lr=lr, device=DEVICE)
        
        return get_weights(self.model), len(self.train_loader.dataset), {"train_loss": loss, "train_accuracy": acc}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        loss, acc = test(self.model, self.val_loader, device=DEVICE)
        return float(loss), len(self.val_loader.dataset), {"accuracy": float(acc)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to local dataset")
    parser.add_argument("--cid", type=str, default="0", help="Client ID")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    if not os.path.exists(args.data_dir):
        print(f"❌ Error: Data directory '{args.data_dir}' does not exist.")
        sys.exit(1)

    print(f"🚀 Client {args.cid} starting on {DEVICE}")

    client = FlowerClient(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        local_epochs=args.local_epochs,
        lr=args.lr
    )

    # WARNING FIX: Use the new start_client API with .to_client()
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(), 
    )