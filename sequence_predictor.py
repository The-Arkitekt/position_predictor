import random
import argparse
import os
import copy

class PositionParameters(object):
    def __init__(self):
        self.items_for_target = -1
    
    def randomize_parameters(self, random_seed):
        random.seed(random_seed)
        self.items_for_target = random.uniform(0.0, 1.0)

    def save_parameters(self, file_path):
        with open(file_path, "w") as f:
            f.write(str(self.items_for_target))

    def load_parameters(self, file_path):
        with open(file_path, "r") as f:
            self.items_for_target = float(f.read().strip())

# Search space is defined as a list of lists.
class SearchSpace(object):
    POSITIONS                   = 8
    MAX_ITEMS_PER_POSITION      = 16
    MAX_ITEM_VALUE              = 4
    POSITION_TIME_PENALTY       = 5.0
    ITEM_TRAVERSAL_TIME_PENALTY = 0.2
    MAX_TARGETS                 = 54

    def __init__(self):
        self.positioned_items        = [[] for _ in range(SearchSpace.POSITIONS)]
        self.sequence_targets        = []
        self.sequence_traversal      = []
        self.sequence_traversal_time = 0.0
        self.position_index          = -1
        self.target_index            = 0
        self.score                   = 0
    
    def randomize_search_space(self, random_seed):
        random.seed(random_seed)
        self.position_index = random.randint(0, SearchSpace.POSITIONS - 1)

        for i in range(len(self.positioned_items)):
            item_count = random.randint(0, SearchSpace.MAX_ITEMS_PER_POSITION)
            self.positioned_items[i] = [random.randint(0, SearchSpace.MAX_ITEM_VALUE) for _ in range(item_count)]

        target_count = random.randint(1, SearchSpace.MAX_TARGETS)
        for i in range(target_count):
            target_item     = random.randint(1, SearchSpace.MAX_ITEM_VALUE)
            target_quantity = random.randint(1, SearchSpace.MAX_ITEMS_PER_POSITION)
            self.sequence_targets.append({'item': target_item, 'quantity': target_quantity})

    def extract_parameters(self, position):
        position_parameters = PositionParameters()

        for item in self.positioned_items[self.position_index]:
            if item == self.sequence_targets[0]['item']:
                position_parameters.items_for_target += 1

        return position_parameters

    def traverse_position(self):
        if self.target_index >= len(self.sequence_targets):
            return

        starting_traversal_length = len(self.sequence_traversal)
        if starting_traversal_length != 0:
            previous_position = self.sequence_traversal[-1]['position']
        else:
            previous_position = self.position_index

        indices_to_remove = []
        for i, item in enumerate(self.positioned_items[self.position_index]):
            if item == self.sequence_targets[self.target_index]['item']:

                print("Item found")
                if len(self.sequence_traversal) == starting_traversal_length:
                    self.sequence_traversal_time += SearchSpace.POSITION_TIME_PENALTY * abs(self.position_index - previous_position)
                self.sequence_traversal_time += SearchSpace.ITEM_TRAVERSAL_TIME_PENALTY
                self.sequence_traversal.append({'position': self.position_index, 'target': self.target_index})
                indices_to_remove.append(i)
                self.sequence_targets[self.target_index]['quantity'] -= 1

                print(self.sequence_targets[self.target_index]['quantity'])

                if self.sequence_targets[self.target_index]['quantity'] == 0:
                    self.target_index += 1
                    break

        for index in reversed(indices_to_remove):
            self.positioned_items[self.position_index][index] = -1


    def score_self(self):
        if len(self.sequence_traversal) == 0:
            self.score = 0
        else:
            self.score = (len(self.sequence_traversal) / self.sequence_traversal_time)

    def save_sequence(self, output_path):
        with open(output_path, "w") as f:
            f.write("Search Space\n")
            f.write("Startin Position: {}\n".format(self.position_index))
            for i, target in enumerate(self.sequence_targets):
                f.write("Target: {}, Item: {}, Quantity: {}\n".format(i, target['item'], target['quantity']))
            for i, items in enumerate(self.positioned_items):
                f.write("Position: {}, Items: {}\n".format(i, items))
            for pair in self.sequence_traversal:
                f.write("(Position: {}, Target: {}, Item: {}), ".format(pair['position'], pair['target'], self.sequence_targets[pair['target']]['item']))

class PositionPredictor(object):
    LEARNING_RATE = 0.2

    def __init__(self, weights: PositionParameters):
        self.weights       = weights
        self.learning_rate = PositionPredictor.LEARNING_RATE

    def predict(self, search_space):
        best_V        = 0
        best_position = None
        best_params   = None
        for position_index in range (len(search_space.positioned_items)):
            params = search_space.extract_parameters(position_index)
            V = params.items_for_target * self.weights.items_for_target
            if V > best_V:
                best_V        = V
                best_position = position_index
                best_params   = params

        print(params.items_for_target)

        # Move to next target if score at all positions is zero
        if best_V == 0:
            search_space.target_index += 1
            return search_space, best_params

        successor = copy.deepcopy(search_space)
        successor.position_index = best_position
        successor.traverse_position()

        return successor, best_params

    def update_weights(self, error, inputs):
        self.weights.items_for_target = self.weights.items_for_target + (PositionPredictor.LEARNING_RATE * error * inputs.items_for_target) 

def train_sequence(search_space: SearchSpace, predictor: PositionPredictor):
    while search_space.target_index <= len(search_space.sequence_targets):
        search_space.score_self()
        successor_space, params = predictor.predict(copy.deepcopy(search_space))
        successor_space.score_self()
        if params is not None:
            predictor.update_weights((successor_space.score - search_space.score), params)
        search_space = copy.deepcopy(successor_space)
    
    return search_space

def predict_sequence(search_space: SearchSpace, predictor: PositionPredictor):
    while search_space.target_index <= len(search_space.sequence_targets):
        successor_space, _ = predictor.predict(copy.deepcopy(search_space))
        search_space = copy.deepcopy(successor_space)
    
    return search_space

parser = argparse.ArgumentParser(prog='Sequence Predictor', description='Predicts most efficient time-bound sequence')
parser.add_argument('--train',      action='store_true')
parser.add_argument('--predict',    action='store_true')
parser.add_argument('--seed_lower', type=int)
parser.add_argument('--seed_upper', type=int)
parser.add_argument('--parameter_file')
parser.add_argument('--output_dir')

def main():

    args = parser.parse_args()

    predictor    = PositionPredictor(PositionParameters())
    search_space = SearchSpace()

    if args.train:
        predictor.weights.randomize_parameters(args.seed_lower)

        for seed in range(args.seed_lower, args.seed_upper):
            search_space.randomize_search_space(seed)
            search_space = train_sequence(search_space, predictor)

        output_file = os.path.join(args.output_dir, 'output_weights.txt')
        predictor.weights.save_parameters(output_file)

    if args.predict:
        if args.parameter_file:
            predictor.weights.load_parameters(args.parameter_file)
        else:
            predictor.weights.randomize_parameters(args.seed_lower)

        for seed in range(args.seed_lower, args.seed_upper):
            search_space.randomize_search_space(seed)
            working_space     = copy.deepcopy(search_space)
            working_space     = predict_sequence(working_space, predictor)
            original_seq_file = os.path.join(args.output_dir, "sequence_original_{}.txt".format(seed))
            search_space.save_sequence(original_seq_file)
            output_file = os.path.join(args.output_dir, "sequence_{}.txt".format(seed))
            working_space.save_sequence(output_file)

if __name__ == '__main__':
    main()