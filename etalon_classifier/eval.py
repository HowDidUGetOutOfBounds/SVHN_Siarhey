import argparse
import os
from model import Model
from evaluator import Evaluator

parser = argparse.ArgumentParser()
parser.add_argument('-d', '--data_dir', default='./data', help='directory to read LMDB files')
parser.add_argument('-c', '--checkpoint', default='./logs/model-407000.pth', type=str,
                    help='path to checkpoint, e.g. ./logs/model-100.pth')

def _eval(path_to_checkpoint_file, path_to_eval_lmdb_dir):
    if not os.path.isfile(path_to_checkpoint_file):
        raise FileNotFoundError(f'Checkpoint not found: {path_to_checkpoint_file}')

    model = Model()
    model.restore(path_to_checkpoint_file)
    model.cuda()

    evaluator = Evaluator(path_to_eval_lmdb_dir)
    accuracy = evaluator.evaluate(model)
    print(f'Evaluate {path_to_checkpoint_file} on {path_to_eval_lmdb_dir}, accuracy = {accuracy:.4f}')

def main(args):
    path_to_test_lmdb_dir = os.path.join(args.data_dir, 'test.lmdb')
    path_to_checkpoint_file = args.checkpoint

    print('Start evaluating')
    _eval(path_to_checkpoint_file, path_to_test_lmdb_dir)
    print('Done')

if __name__ == '__main__':
    main(parser.parse_args())
