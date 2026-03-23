import os
import logging
from typing import List, Tuple, Dict, Optional, OrderedDict
import flwr as fl
import numpy as np
import torch
import warnings
from flwr.common import Metrics
from task import get_model

# WARNING FIX: Suppress Flower deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="flwr")

# Configure Logging
logging.getLogger("flwr").setLevel(logging.ERROR)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Server")

def save_weights_as_pth(ndarrays: List[np.ndarray], out_path: str):
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        dummy_model = get_model(device=torch.device('cpu')) 
        state_dict_keys = list(dummy_model.state_dict().keys())
        
        if len(ndarrays) != len(state_dict_keys):
            logger.error("Parameter length mismatch during save.")
            return

        new_state_dict = OrderedDict()
        for key, val_np in zip(state_dict_keys, ndarrays):
            new_state_dict[key] = torch.tensor(val_np)
        
        torch.save(new_state_dict, out_path)
        logger.info(f"💾 Saved NEW BEST MODEL to {out_path}")
    except Exception as e:
        logger.error(f"Failed to save weights: {e}")

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    if sum(examples) == 0:
        return {"accuracy": 0}
    return {"accuracy": sum(accuracies) / sum(examples)}

class BestModelStrategy(fl.server.strategy.FedAvg):
    def __init__(self, save_dir="global_weights", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_dir = save_dir
        self.best_accuracy = 0.0
        self.latest_weights = None 

    def aggregate_fit(self, server_round, results, failures):
        aggregated_result = super().aggregate_fit(server_round, results, failures)
        if aggregated_result is not None:
            parameters, _ = aggregated_result
            self.latest_weights = fl.common.parameters_to_ndarrays(parameters)
        return aggregated_result

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        
        if metrics and "accuracy" in metrics:
            current_acc = metrics["accuracy"]
            logger.info(f"Round {server_round} Accuracy: {current_acc:.4f}")
            
            # Save if better
            if current_acc > self.best_accuracy:
                self.best_accuracy = current_acc
                logger.info(f"🏆 New Best Accuracy found! ({self.best_accuracy:.4%})")
                
                if self.latest_weights:
                    filename = os.path.join(self.save_dir, "best_model.pth")
                    save_weights_as_pth(self.latest_weights, filename)
        
        return loss, metrics

def fit_config(server_round: int):
    return {"server_round": server_round, "local_epochs": 1, "lr": 1e-4 if server_round < 10 else 1e-5}

def main(server_address, num_rounds, min_clients, initial_weights_path):
    initial_parameters = None
    if initial_weights_path and os.path.exists(initial_weights_path):
        logger.info(f"📂 Loading initial weights from: {initial_weights_path}")
        try:
            state_dict = torch.load(initial_weights_path, map_location='cpu', weights_only=False)
            ndarrays = [val.numpy() for val in state_dict.values()]
            initial_parameters = fl.common.ndarrays_to_parameters(ndarrays)
            logger.info("✅ Initial weights loaded successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to load initial weights: {e}")
            return

    strategy = BestModelStrategy(
        save_dir="global_weights",
        fraction_fit=1.0,
        fraction_evaluate=1.0, 
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        on_fit_config_fn=fit_config,
        evaluate_metrics_aggregation_fn=weighted_average, 
        initial_parameters=initial_parameters
    )

    logger.info("Starting Server...")
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-address", type=str, default="0.0.0.0:8080")
    parser.add_argument("--num-rounds", type=int, default=5)
    parser.add_argument("--min-clients", type=int, default=2)
    parser.add_argument("--initial-weights", type=str, default=None)
    args = parser.parse_args()

    main(args.server_address, args.num_rounds, args.min_clients, args.initial_weights)