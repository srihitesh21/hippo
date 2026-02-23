"""
This file contains code that will kick off training and testing processes
"""
import os
import json
import numpy as np

from experiments.UNetExperiment import UNetExperiment
from data_prep.HippocampusDatasetLoader import LoadHippocampusData

class Config:
    """
    Holds configuration parameters
    """
    def __init__(self):
        self.name = "Basic_unet"
        self.root_dir = r"/home/workspace/out/"
        self.n_epochs = 10
        self.learning_rate = 0.0002
        self.batch_size = 8
        self.patch_size = 64
        self.test_results_dir = "../out"

if __name__ == "__main__":
    # Get configuration

    # TASK: Fill in parameters of the Config class and specify directory where the data is stored and 
    # directory where results will go
    c = Config()

    # Load data
    print("Loading data...")

    # TASK: LoadHippocampusData is not complete. Go to the implementation and complete it. 
    data = LoadHippocampusData(c.root_dir, y_shape = c.patch_size, z_shape = c.patch_size)
    print(f"Loaded {len(data)} samples.")
    if len(data) == 0:
        raise ValueError("No data loaded. Please check the dataset path and format.")



    # Create test-train-val split
    # In a real world scenario you would probably do multiple splits for 
    # multi-fold training to improve your model quality

    keys = range(len(data))

    # Here, random permutation of keys array would be useful in case if we do something like 
    # a k-fold training and combining the results. 

    split = dict()

    # TASK: create three keys in the dictionary: "train", "val" and "test". In each key, store
    # the array with indices of training volumes to be used for training, validation 
    # and testing respectively.
   

    # Set up and run experiment
    '''
    countk=0
    for ind in range(len(keys)):
        if countk < (0.6*len(keys)):
            split.setdefault('train',[])
            split['train'].append(keys[ind])
            countk += 1
            continue
        elif countk < (0.8*len(keys)):
            split.setdefault('val',[])
            split['val'].append(keys[ind])
            countk += 1
            continue
            
        else:
            split.setdefault('test',[])
            split['test'].append(keys[ind])
            countk += 1'''
    '''
    # Create test-train-val split
    keys = range(len(data))
    keys = np.random.permutation(np.array(keys))
    split = dict()

    # Split data into 60% training, 20% validation, and 20% testing
    split['train'] = keys[:int(0.6*len(keys))]
    split['val'] = keys[int(0.6*len(keys)):int(0.8*len(keys))]
    split['test'] = keys[int(0.8*len(keys)):]'''
    keys = np.arange(len(data))
    keys = np.random.permutation(keys)
    split = dict()

    # Split data into 60% training, 20% validation, and 20% testing
    split['train'] = keys[:int(0.6 * len(keys))].tolist()
    split['val'] = keys[int(0.6 * len(keys)):int(0.8 * len(keys))].tolist()
    split['test'] = keys[int(0.8 * len(keys)):].tolist()
    print(f"Training indices: {split['train']}")
    print(f"Validation indices: {split['val']}")
    print(f"Testing indices: {split['test']}")

    
    
        
    
    # TASK: Class UNetExperiment has missing pieces. Go to the file and fill them in
    exp = UNetExperiment(c, split, data)

    # You could free up memory by deleting the dataset
    # as it has been copied into loaders
    # del dataset 

    # run training
    exp.run()

    # prep and run testing

    # TASK: Test method is not complete. Go to the method and complete it
    results_json = exp.run_test()

    results_json["config"] = vars(c)

    with open(os.path.join(exp.out_dir, "results.json"), 'w') as out_file:
        json.dump(results_json, out_file, indent=2, separators=(',', ': '))

