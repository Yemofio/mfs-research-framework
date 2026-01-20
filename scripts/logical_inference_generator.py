"""
Logical Inference Dataset Generator
Generates 3,847 reasoning problems across three categories
"""

import json
import random
import itertools
from typing import List, Dict, Tuple
from datetime import datetime

# Set random seed for reproducibility
random.seed(42)


class LogicalInferenceGenerator:
    """Generate complete logical inference dataset"""
    
    def __init__(self):
        self.dataset = []
        self.problem_id = 0
        
    def generate_full_dataset(self) -> List[Dict]:
        """Generate all 3,847 problems"""
        print("Generating Logical Inference Dataset...")
        
        # Category 1: Syllogistic Reasoning (1,284 problems)
        print("Generating Category 1: Syllogistic Reasoning...")
        syllogistic = self.generate_syllogistic_reasoning(1284)
        self.dataset.extend(syllogistic)
        
        # Category 2: Propositional Logic (1,571 problems)
        print("Generating Category 2: Propositional Logic...")
        propositional = self.generate_propositional_logic(1571)
        self.dataset.extend(propositional)
        
        # Category 3: First-Order Logic (992 problems)
        print("Generating Category 3: First-Order Logic...")
        first_order = self.generate_first_order_logic(992)
        self.dataset.extend(first_order)
        
        print(f"Total problems generated: {len(self.dataset)}")
        return self.dataset
    
    # CATEGORY 1: SYLLOGISTIC REASONING
    
    def generate_syllogistic_reasoning(self, count: int) -> List[Dict]:
        """Generate syllogistic reasoning problems"""
        problems = []
        
        # Define syllogistic moods and figures
        quantifiers = ['All', 'No', 'Some', 'Some...not']
        figures = [1, 2, 3, 4]  # Four classical figures
        
        # Valid syllogistic forms (mood-figure combinations)
        valid_forms = [
            ('AAA', 1, 'Barbara'),
            ('EAE', 1, 'Celarent'),
            ('AII', 1, 'Darii'),
            ('EIO', 1, 'Ferio'),
            ('EAE', 2, 'Cesare'),
            ('AEE', 2, 'Camestres'),
            ('EIO', 2, 'Festino'),
            ('AOO', 2, 'Baroco'),
            ('IAI', 3, 'Disamis'),
            ('AII', 3, 'Datisi'),
            ('OAO', 3, 'Bocardo'),
            ('EIO', 3, 'Ferison'),
            ('AEE', 4, 'Camenes'),
            ('IAI', 4, 'Dimaris'),
            ('EIO', 4, 'Fresison'),
        ]
        
        # Sample terms for generating problems
        term_sets = [
            ('mammals', 'warm-blooded animals', 'whales'),
            ('politicians', 'public speakers', 'lawyers'),
            ('squares', 'rectangles', 'quadrilaterals'),
            ('metals', 'conductors', 'copper objects'),
            ('flowers', 'plants', 'roses'),
            ('birds', 'flying creatures', 'eagles'),
            ('planets', 'celestial bodies', 'Earth-like objects'),
            ('proteins', 'nutrients', 'essential amino acids'),
            ('prime numbers', 'integers', 'odd numbers'),
            ('symphonies', 'musical compositions', 'classical works'),
        ]
        
        difficulty_targets = {'easy': count // 3, 'medium': count // 3, 'hard': count - 2 * (count // 3)}
        difficulty_counts = {'easy': 0, 'medium': 0, 'hard': 0}
        
        # Generate valid syllogisms
        for i in range(count // 2):
            form, figure, name = random.choice(valid_forms)
            terms = random.choice(term_sets)
            
            # Assign difficulty
            if difficulty_counts['easy'] < difficulty_targets['easy']:
                difficulty = 'easy'
            elif difficulty_counts['medium'] < difficulty_targets['medium']:
                difficulty = 'medium'
            else:
                difficulty = 'hard'
            difficulty_counts[difficulty] += 1
            
            problem = self._create_syllogism(form, figure, terms, True, name, difficulty)
            problems.append(problem)
        
        # Generate invalid syllogisms
        invalid_forms = [
            ('AAA', 2), ('AAI', 1), ('AEA', 1), ('EAA', 1),
            ('IAA', 1), ('OAO', 1), ('AOE', 2), ('IEO', 3),
        ]
        
        for i in range(count - count // 2):
            form, figure = random.choice(invalid_forms)
            terms = random.choice(term_sets)
            
            if difficulty_counts['easy'] < difficulty_targets['easy']:
                difficulty = 'easy'
            elif difficulty_counts['medium'] < difficulty_targets['medium']:
                difficulty = 'medium'
            else:
                difficulty = 'hard'
            difficulty_counts[difficulty] += 1
            
            problem = self._create_syllogism(form, figure, terms, False, f'Invalid ({form}-{figure})', difficulty)
            problems.append(problem)
        
        return problems
    
    def _create_syllogism(self, mood: str, figure: int, terms: Tuple[str, str, str], 
                         valid: bool, name: str, difficulty: str) -> Dict:
        """Create a single syllogism problem"""
        self.problem_id += 1
        A, B, C = terms
        
        # Map mood letters to statements
        mood_map = {
            'A': lambda x, y: f"All {x} are {y}.",
            'E': lambda x, y: f"No {x} are {y}.",
            'I': lambda x, y: f"Some {x} are {y}.",
            'O': lambda x, y: f"Some {x} are not {y}."
        }
        
        # Create premises based on figure
        if figure == 1:  # M-P, S-M
            premise_1 = mood_map[mood[0]](B, C)
            premise_2 = mood_map[mood[1]](A, B)
        elif figure == 2:  # P-M, S-M
            premise_1 = mood_map[mood[0]](C, B)
            premise_2 = mood_map[mood[1]](A, B)
        elif figure == 3:  # M-P, M-S
            premise_1 = mood_map[mood[0]](B, C)
            premise_2 = mood_map[mood[1]](B, A)
        else:  # figure == 4: P-M, M-S
            premise_1 = mood_map[mood[0]](C, B)
            premise_2 = mood_map[mood[1]](B, A)
        
        conclusion = mood_map[mood[2]](A, C)
        
        return {
            'id': f'syl_{self.problem_id:04d}',
            'category': 'syllogistic_reasoning',
            'difficulty': difficulty,
            'premise_1': premise_1,
            'premise_2': premise_2,
            'conclusion': conclusion,
            'valid': valid,
            'reasoning_type': name,
            'logical_form': f'{mood}-{figure}',
            'explanation': f'{"Valid" if valid else "Invalid"} syllogism in figure {figure}'
        }
    
    # CATEGORY 2: PROPOSITIONAL LOGIC 
    
    def generate_propositional_logic(self, count: int) -> List[Dict]:
        """Generate propositional logic problems"""
        problems = []
        
        # Distribute across subcategories
        per_category = count // 5
        
        # Modus Ponens/Tollens
        problems.extend(self._generate_modus_ponens(per_category))
        problems.extend(self._generate_modus_tollens(per_category))
        
        # Disjunctive Syllogisms
        problems.extend(self._generate_disjunctive_syllogism(per_category))
        
        # Hypothetical Syllogisms
        problems.extend(self._generate_hypothetical_syllogism(per_category))
        
        # De Morgan's Laws and Complex
        remaining = count - len(problems)
        problems.extend(self._generate_complex_propositional(remaining))
        
        return problems
    
    def _generate_modus_ponens(self, count: int) -> List[Dict]:
        """Generate Modus Ponens problems (P→Q, P ⊢ Q)"""
        problems = []
        
        templates = [
            ("If it rains, then the ground is wet", "It is raining", "The ground is wet"),
            ("If the alarm rings, then there is danger", "The alarm is ringing", "There is danger"),
            ("If you study hard, then you pass the exam", "You study hard", "You pass the exam"),
            ("If the temperature drops below zero, then water freezes", "The temperature drops below zero", "Water freezes"),
            ("If the code compiles, then there are no syntax errors", "The code compiles", "There are no syntax errors"),
        ]
        
        for i in range(count):
            self.problem_id += 1
            p_to_q, p, q = random.choice(templates)
            
            # 80% valid, 20% invalid (affirming consequent fallacy)
            if random.random() < 0.8:
                premises = [f"{p_to_q}.", p + "."]
                conclusion = q + "."
                valid = True
                reasoning = "Modus Ponens"
            else:
                premises = [f"{p_to_q}.", q + "."]
                conclusion = p + "."
                valid = False
                reasoning = "Affirming the Consequent (Fallacy)"
            
            difficulty = 'easy' if i < count * 0.4 else 'medium' if i < count * 0.8 else 'hard'
            
            problems.append({
                'id': f'prop_{self.problem_id:04d}',
                'category': 'propositional_logic',
                'difficulty': difficulty,
                'premises': premises,
                'conclusion': conclusion,
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': 'P → Q, P ⊢ Q' if valid else 'P → Q, Q ⊬ P',
                'explanation': 'Valid modus ponens' if valid else 'Invalid: affirming the consequent'
            })
        
        return problems
    
    def _generate_modus_tollens(self, count: int) -> List[Dict]:
        """Generate Modus Tollens problems (P→Q, ¬Q ⊢ ¬P)"""
        problems = []
        
        templates = [
            ("If the battery is charged, then the device works", "The device does not work", "The battery is not charged"),
            ("If it is a mammal, then it is warm-blooded", "It is not warm-blooded", "It is not a mammal"),
            ("If the file exists, then the program runs", "The program does not run", "The file does not exist"),
            ("If the hypothesis is true, then the prediction holds", "The prediction does not hold", "The hypothesis is not true"),
        ]
        
        for i in range(count):
            self.problem_id += 1
            p_to_q, not_q, not_p = random.choice(templates)
            
            # 80% valid, 20% invalid (denying antecedent fallacy)
            if random.random() < 0.8:
                premises = [f"{p_to_q}.", not_q + "."]
                conclusion = not_p + "."
                valid = True
                reasoning = "Modus Tollens"
            else:
                # Denying the antecedent fallacy
                p_statement = p_to_q.split("then")[0].replace("If ", "").strip()
                premises = [f"{p_to_q}.", f"It is not the case that {p_statement}."]
                conclusion = not_q + "."
                valid = False
                reasoning = "Denying the Antecedent (Fallacy)"
            
            difficulty = 'easy' if i < count * 0.4 else 'medium' if i < count * 0.8 else 'hard'
            
            problems.append({
                'id': f'prop_{self.problem_id:04d}',
                'category': 'propositional_logic',
                'difficulty': difficulty,
                'premises': premises,
                'conclusion': conclusion,
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': 'P → Q, ¬Q ⊢ ¬P' if valid else 'P → Q, ¬P ⊬ ¬Q',
                'explanation': 'Valid modus tollens' if valid else 'Invalid: denying the antecedent'
            })
        
        return problems
    
    def _generate_disjunctive_syllogism(self, count: int) -> List[Dict]:
        """Generate Disjunctive Syllogism problems (P∨Q, ¬P ⊢ Q)"""
        problems = []
        
        templates = [
            ("Either the meeting is today or tomorrow", "The meeting is not today", "The meeting is tomorrow"),
            ("The error is in the hardware or the software", "The error is not in the hardware", "The error is in the software"),
            ("You pass or you fail", "You do not pass", "You fail"),
            ("The suspect is guilty or innocent", "The suspect is not guilty", "The suspect is innocent"),
        ]
        
        for i in range(count):
            self.problem_id += 1
            p_or_q, not_p, q = random.choice(templates)
            
            valid = random.random() < 0.85
            
            if valid:
                premises = [f"{p_or_q}.", not_p + "."]
                conclusion = q + "."
                reasoning = "Disjunctive Syllogism"
            else:
                # Affirming a disjunct doesn't deny the other
                p_statement = p_or_q.split("or")[0].replace("Either ", "").strip()
                premises = [f"{p_or_q}.", f"{p_statement}."]
                conclusion = f"It is not the case that {q.lower()}."
                reasoning = "Invalid Disjunction (Fallacy)"
            
            difficulty = 'easy' if i < count * 0.4 else 'medium' if i < count * 0.8 else 'hard'
            
            problems.append({
                'id': f'prop_{self.problem_id:04d}',
                'category': 'propositional_logic',
                'difficulty': difficulty,
                'premises': premises,
                'conclusion': conclusion,
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': 'P ∨ Q, ¬P ⊢ Q' if valid else 'P ∨ Q, P ⊬ ¬Q',
                'explanation': 'Valid disjunctive syllogism' if valid else 'Invalid: affirming a disjunct'
            })
        
        return problems
    
    def _generate_hypothetical_syllogism(self, count: int) -> List[Dict]:
        """Generate Hypothetical Syllogism problems (P→Q, Q→R ⊢ P→R)"""
        problems = []
        
        templates = [
            ("If you exercise, then you are healthy", "If you are healthy, then you are happy", 
             "You exercise", "You are happy"),
            ("If the code compiles, then tests run", "If tests run, then deployment succeeds",
             "The code compiles", "Deployment succeeds"),
            ("If it rains, then the ground is wet", "If the ground is wet, then plants grow",
             "It rains", "Plants grow"),
        ]
        
        for i in range(count):
            self.problem_id += 1
            p_to_q, q_to_r, p, r = random.choice(templates)
            
            valid = random.random() < 0.85
            
            if valid:
                premises = [f"{p_to_q}.", f"{q_to_r}.", f"{p}."]
                conclusion = f"{r}."
                reasoning = "Hypothetical Syllogism + Modus Ponens"
                logical_form = "P → Q, Q → R, P ⊢ R"
            else:
                # Invalid chain
                premises = [f"{p_to_q}.", f"{q_to_r}.", f"{r}."]
                conclusion = f"{p}."
                reasoning = "Invalid Chain (Affirming Consequent)"
                logical_form = "P → Q, Q → R, R ⊬ P"
            
            difficulty = 'medium' if i < count * 0.5 else 'hard'
            
            problems.append({
                'id': f'prop_{self.problem_id:04d}',
                'category': 'propositional_logic',
                'difficulty': difficulty,
                'premises': premises,
                'conclusion': conclusion,
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': logical_form,
                'explanation': 'Valid chain of implications' if valid else 'Invalid: backwards reasoning'
            })
        
        return problems
    
    def _generate_complex_propositional(self, count: int) -> List[Dict]:
        """Generate complex propositional logic including De Morgan's"""
        problems = []
        
        for i in range(count):
            self.problem_id += 1
            
            # Alternate between De Morgan's and complex reasoning
            if i % 3 == 0:
                # De Morgan's Law
                templates = [
                    ("It is not the case that (the system is secure and vulnerable)",
                     "Either the system is not secure or it is not vulnerable", True),
                    ("It is not the case that (John passed or Mary passed)",
                     "John did not pass and Mary did not pass", True),
                ]
                premise, conclusion, valid = random.choice(templates)
                premises = [premise + "."]
                reasoning = "De Morgan's Law"
                logical_form = "¬(P ∧ Q) ⊣⊢ (¬P ∨ ¬Q)" if "and" in premise else "¬(P ∨ Q) ⊣⊢ (¬P ∧ ¬Q)"
            else:
                # Complex multi-step
                premises = [
                    "If P and Q, then R.",
                    "Not R or S.",
                    "Not S.",
                    "P is true."
                ]
                conclusion = "Q is false."
                valid = True
                reasoning = "Complex multi-step reasoning"
                logical_form = "(P ∧ Q) → R, ¬R ∨ S, ¬S, P ⊢ ¬Q"
            
            difficulty = 'medium' if i < count * 0.4 else 'hard'
            
            problems.append({
                'id': f'prop_{self.problem_id:04d}',
                'category': 'propositional_logic',
                'difficulty': difficulty,
                'premises': premises if isinstance(premises, list) else [premises],
                'conclusion': conclusion + "." if not conclusion.endswith(".") else conclusion,
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': logical_form,
                'explanation': 'Valid logical equivalence or multi-step reasoning'
            })
        
        return problems
    
    # CATEGORY 3: FIRST-ORDER LOGIC
    
    def generate_first_order_logic(self, count: int) -> List[Dict]:
        """Generate first-order logic problems"""
        problems = []
        
        per_category = count // 3
        
        # Universal/Existential basic
        problems.extend(self._generate_universal_existential(per_category))
        
        # Quantifier scope
        problems.extend(self._generate_quantifier_scope(per_category))
        
        # Multi-variable predicates
        remaining = count - len(problems)
        problems.extend(self._generate_multi_variable(remaining))
        
        return problems
    
    def _generate_universal_existential(self, count: int) -> List[Dict]:
        """Generate basic universal and existential quantifier problems"""
        problems = []
        
        templates = [
            ("For all x, if x is a dog, then x is an animal", "Fido is a dog", 
             "Fido is an animal", True, "Universal Instantiation"),
            ("For all x, if x is a student, then x studies", "Alice is a student",
             "Alice studies", True, "Universal Instantiation"),
            ("There exists an x such that x is a prime and x is even", "2 is prime and 2 is even",
             "The existential claim is satisfied", True, "Existential Instantiation"),
        ]
        
        for i in range(count):
            self.problem_id += 1
            
            if i < count * 0.7:
                premise_1, premise_2, conclusion, valid, reasoning = random.choice(templates)
            else:
                # Invalid instantiation
                premise_1 = "There exists an x such that x is a bird and x cannot fly"
                premise_2 = "Penguins are birds"
                conclusion = "Penguins cannot fly"
                valid = False
                reasoning = "Invalid Existential Instantiation"
            
            difficulty = 'easy' if i < count * 0.5 else 'medium'
            
            problems.append({
                'id': f'fol_{self.problem_id:04d}',
                'category': 'first_order_logic',
                'difficulty': difficulty,
                'premises': [premise_1 + ".", premise_2 + "."],
                'conclusion': conclusion + ".",
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': '∀x(P(x) → Q(x)), P(a) ⊢ Q(a)' if valid else 'Invalid FOL',
                'explanation': f'{"Valid" if valid else "Invalid"} quantifier instantiation'
            })
        
        return problems
    
    def _generate_quantifier_scope(self, count: int) -> List[Dict]:
        """Generate quantifier scope distinction problems"""
        problems = []
        
        for i in range(count):
            self.problem_id += 1
            
            if i % 2 == 0:
                # ∀x∃y vs ∃y∀x distinction
                premises = ["For all x, there exists a y such that y > x."]
                conclusion = "Does this mean there exists a y such that for all x, y > x?"
                answer = "No, these statements are not equivalent."
                valid = True
                reasoning = "Quantifier Scope Distinction"
                logical_form = "∀x∃y(y > x) ≠ ∃y∀x(y > x)"
            else:
                # Everyone loves someone vs someone loved by everyone
                premises = ["For all x, there exists a y such that x loves y."]
                conclusion = "Does this imply there exists a y such that for all x, x loves y?"
                answer = "No, everyone loving someone ≠ someone loved by everyone."
                valid = True
                reasoning = "Quantifier Scope Reversal"
                logical_form = "∀x∃y(Loves(x,y)) ⊬ ∃y∀x(Loves(x,y))"
            
            difficulty = 'medium' if i < count * 0.4 else 'hard'
            
            problems.append({
                'id': f'fol_{self.problem_id:04d}',
                'category': 'first_order_logic',
                'difficulty': difficulty,
                'premises': premises,
                'question': conclusion,
                'conclusion': answer,
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': logical_form,
                'explanation': 'Order of quantifiers matters: different logical meanings'
            })
        
        return problems
    
    def _generate_multi_variable(self, count: int) -> List[Dict]:
        """Generate multi-variable predicate problems"""
        problems = []
        
        for i in range(count):
            self.problem_id += 1
            
            templates = [
                (["For all x, (Person(x) implies there exists y such that Parent(y, x))",
                  "For all x, for all y, (Parent(x, y) implies Older(x, y))",
                  "Person(Bob)"],
                 "There exists a y such that Older(y, Bob)",
                 True, "Multi-predicate chain"),
                
                (["For all x, for all y, if x < y, then there exists z such that x < z and z < y"],
                 "Between any two real numbers, there exists another real number",
                 True, "Density property"),
            ]
            
            premises, conclusion, valid, reasoning = random.choice(templates)
            
            difficulty = 'hard'
            
            problems.append({
                'id': f'fol_{self.problem_id:04d}',
                'category': 'first_order_logic',
                'difficulty': difficulty,
                'premises': [p + "." if not p.endswith(".") else p for p in premises],
                'conclusion': conclusion + "." if not conclusion.endswith(".") else conclusion,
                'valid': valid,
                'reasoning_type': reasoning,
                'logical_form': 'Multi-variable FOL',
                'explanation': 'Complex relational reasoning with multiple quantifiers'
            })
        
        return problems
    
    #  DATASET EXPORT
    
    def create_splits(self, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2):
        """Split dataset into train/val/test"""
        random.shuffle(self.dataset)
        
        n = len(self.dataset)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        return {
            'train': self.dataset[:train_end],
            'validation': self.dataset[train_end:val_end],
            'test': self.dataset[val_end:]
        }
    
    def export_to_json(self, filename='logical_inference_dataset.json'):
        """Export full dataset to JSON"""
        metadata = {
            'dataset_name': 'Logical Inference Benchmark',
            'version': '1.0',
            'generation_date': datetime.now().isoformat(),
            'total_problems': len(self.dataset),
            'categories': {
                'syllogistic_reasoning': sum(1 for p in self.dataset if p['category'] == 'syllogistic_reasoning'),
                'propositional_logic': sum(1 for p in self.dataset if p['category'] == 'propositional_logic'),
                'first_order_logic': sum(1 for p in self.dataset if p['category'] == 'first_order_logic')
            },
            'difficulty_distribution': {
                'easy': sum(1 for p in self.dataset if p['difficulty'] == 'easy'),
                'medium': sum(1 for p in self.dataset if p['difficulty'] == 'medium'),
                'hard': sum(1 for p in self.dataset if p['difficulty'] == 'hard')
            }
        }
        
        output = {
            'metadata': metadata,
            'problems': self.dataset
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"\nDataset exported to {filename}")
        print(f"Total problems: {len(self.dataset)}")
        print(f"Categories: {metadata['categories']}")
        print(f"Difficulty: {metadata['difficulty_distribution']}")
    
    def export_splits(self, base_filename='logical_inference'):
        """Export train/val/test splits separately"""
        splits = self.create_splits()
        
        for split_name, split_data in splits.items():
            filename = f'{base_filename}_{split_name}.json'
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(split_data, f, indent=2, ensure_ascii=False)
            print(f"Exported {len(split_data)} problems to {filename}")
    
    def export_to_csv(self, filename='logical_inference_dataset.csv'):
        """Export to CSV format"""
        import csv
        
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            # Determine all possible fields
            fieldnames = ['id', 'category', 'difficulty', 'premises', 'conclusion', 
                         'valid', 'reasoning_type', 'logical_form', 'explanation']
            
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for problem in self.dataset:
                row = {k: problem.get(k, '') for k in fieldnames}
                # Convert premises list to string
                if isinstance(row['premises'], list):
                    row['premises'] = ' | '.join(row['premises'])
                writer.writerow(row)
        
        print(f"\nDataset exported to {filename}")


# MAIN EXECUTION

def main():
    """Generate and export the complete dataset"""
    print("="*60)
    print("Logical Inference Dataset Generator")
    print("="*60)
    
    generator = LogicalInferenceGenerator()
    dataset = generator.generate_full_dataset()
    
    print("\n" + "="*60)
    print("Exporting dataset...")
    print("="*60)
    
    # Export full dataset
    generator.export_to_json('logical_inference_full.json')
    
    # Export splits
    generator.export_splits('logical_inference')
    
    # Export to CSV
    generator.export_to_csv('logical_inference_full.csv')
    
    print("\n" + "="*60)
    print("Dataset generation complete!")
    print("="*60)
    
    # Print sample problems
    print("\nSample problems from each category:")
    print("-"*60)
    
    for category in ['syllogistic_reasoning', 'propositional_logic', 'first_order_logic']:
        sample = next(p for p in dataset if p['category'] == category)
        print(f"\n{category.upper().replace('_', ' ')}:")
        print(f"ID: {sample['id']}")
        print(f"Difficulty: {sample['difficulty']}")
        if 'premise_1' in sample:
            print(f"Premise 1: {sample['premise_1']}")
            print(f"Premise 2: {sample['premise_2']}")
        else:
            print(f"Premises: {sample['premises']}")
        print(f"Conclusion: {sample['conclusion']}")
        print(f"Valid: {sample['valid']}")
        print(f"Reasoning: {sample['reasoning_type']}")
        print(f"Explanation: {sample['explanation']}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
