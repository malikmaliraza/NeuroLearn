"""
Topic-tagged quiz questions (introductory Python). Each entry:
  (topic, question, [options], index_of_correct_option, explanation)
Add or edit questions here; run `python -m scripts.seed_demo --reset` to reload them.
"""

TOPICS = ["Variables & Types", "Conditionals", "Loops", "Functions", "Lists",
          "Strings", "Dictionaries"]

PRACTICE = {
    "Variables & Types": "Revise int, float, str and bool; practise type() and int()/str() conversions.",
    "Conditionals": "Write 5 small if/elif/else programs (grades, even/odd, leap year).",
    "Loops": "Trace for/while loops on paper; practise range(), break and continue.",
    "Functions": "Write functions with parameters, return values and default arguments.",
    "Lists": "Practise indexing, slicing, append/remove and list comprehensions.",
    "Strings": "Practise slicing, .split(), .join(), .upper() and f-strings.",
    "Dictionaries": "Practise creating dicts, .get(), looping over .items() and counting words.",
}

QUESTIONS = [
    # Variables & Types
    ("Variables & Types", "What is the type of the value 3.0 in Python?",
     ["int", "float", "str", "bool"], 1, "A number with a decimal point is a float."),
    ("Variables & Types", "What does int('7') + 3 evaluate to?",
     ["'73'", "10", "Error", "'10'"], 1, "int('7') converts the string to 7, and 7 + 3 = 10."),
    ("Variables & Types", "Which of these is a valid variable name?",
     ["2total", "total-sum", "total_sum", "class"], 2,
     "Names cannot start with a digit, contain '-', or be keywords like class."),
    ("Variables & Types", "What is the result of 7 // 2?",
     ["3.5", "3", "4", "1"], 1, "// is floor division, so 7 // 2 = 3."),
    ("Variables & Types", "What does bool(0) return?",
     ["True", "False", "0", "None"], 1, "0 is 'falsy', so bool(0) is False."),
    # Conditionals
    ("Conditionals", "What is printed?  x = 5\nif x > 3:\n    print('A')\nelse:\n    print('B')",
     ["A", "B", "A and B", "Nothing"], 0, "5 > 3 is True, so the if branch runs."),
    ("Conditionals", "Which keyword checks another condition after if?",
     ["else if", "elseif", "elif", "then"], 2, "Python uses elif."),
    ("Conditionals", "What does (3 > 2) and (2 > 5) evaluate to?",
     ["True", "False", "Error", "None"], 1, "and is True only if both sides are True."),
    ("Conditionals", "x = 0. Which branch runs?  if x: ... else: ...",
     ["if", "else", "both", "neither"], 1, "0 is falsy, so the else branch runs."),
    ("Conditionals", "What does 'a' in 'apple' return?",
     ["True", "False", "1", "Error"], 0, "in checks membership; 'a' is in 'apple'."),
    # Loops
    ("Loops", "How many times does  for i in range(5):  run?",
     ["4", "5", "6", "Infinite"], 1, "range(5) gives 0,1,2,3,4: five values."),
    ("Loops", "What does range(2, 10, 3) produce?",
     ["2, 5, 8", "2, 5, 8, 11", "3, 6, 9", "2, 3, 4"], 0, "Start 2, step 3, stop before 10."),
    ("Loops", "Which statement exits a loop immediately?",
     ["continue", "pass", "break", "exit"], 2, "break leaves the loop."),
    ("Loops", "What is total after:  total = 0\nfor n in [1, 2, 3]:\n    total += n",
     ["3", "6", "123", "0"], 1, "1 + 2 + 3 = 6."),
    ("Loops", "What does continue do inside a loop?",
     ["Stops the loop", "Skips to the next iteration", "Restarts the loop", "Nothing"], 1,
     "continue skips the rest of the current iteration."),
    # Functions
    ("Functions", "Which keyword defines a function?",
     ["func", "def", "function", "define"], 1, "Functions are defined with def."),
    ("Functions", "What does a function return if it has no return statement?",
     ["0", "''", "None", "Error"], 2, "Without return, a function returns None."),
    ("Functions", "def f(a, b=2): return a * b.  What is f(3)?",
     ["3", "5", "6", "Error"], 2, "b uses its default 2, so 3 * 2 = 6."),
    ("Functions", "What is printed?  def g(x):\n    x = x + 1\nn = 1\ng(n)\nprint(n)",
     ["1", "2", "None", "Error"], 0, "Reassigning x inside g does not change n outside."),
    ("Functions", "What is a lambda?",
     ["A loop", "A small anonymous function", "A module", "A list type"], 1,
     "lambda creates a small unnamed function, e.g. lambda x: x * 2."),
    # Lists
    ("Lists", "nums = [10, 20, 30]. What is nums[-1]?",
     ["10", "20", "30", "Error"], 2, "Index -1 is the last element."),
    ("Lists", "What does [1, 2, 3, 4][1:3] give?",
     ["[1, 2]", "[2, 3]", "[2, 3, 4]", "[1, 2, 3]"], 1, "Slice from index 1 up to (not including) 3."),
    ("Lists", "Which method adds an item to the end of a list?",
     ["add()", "push()", "append()", "insert_end()"], 2, "list.append(x) adds x at the end."),
    ("Lists", "What is len([[1, 2], [3]])?",
     ["1", "2", "3", "4"], 1, "The outer list has two elements (two inner lists)."),
    ("Lists", "What does [x * 2 for x in range(3)] produce?",
     ["[0, 2, 4]", "[2, 4, 6]", "[0, 1, 2]", "[1, 2, 3]"], 0, "range(3) is 0,1,2; doubled gives 0,2,4."),
    # Strings
    ("Strings", "What is 'hello'[1]?",
     ["h", "e", "l", "Error"], 1, "Indexing starts at 0, so index 1 is 'e'."),
    ("Strings", "What does 'a,b,c'.split(',') return?",
     ["'abc'", "['a', 'b', 'c']", "('a', 'b', 'c')", "['a,b,c']"], 1, "split returns a list of parts."),
    ("Strings", "What is '-'.join(['x', 'y', 'z'])?",
     ["'xyz'", "'x-y-z'", "['x-y-z']", "'-x-y-z-'"], 1, "join puts the separator between items."),
    ("Strings", "Strings in Python are...",
     ["mutable", "immutable", "lists", "numbers"], 1, "You cannot change a string in place."),
    ("Strings", "name = 'Ali'. What is f'Hi {name}!'?",
     ["'Hi {name}!'", "'Hi Ali!'", "'Hi name!'", "Error"], 1, "f-strings insert the variable's value."),
    # Dictionaries
    ("Dictionaries", "d = {'a': 1, 'b': 2}. What is d['b']?",
     ["1", "2", "'b'", "Error"], 1, "Dictionary values are accessed by key."),
    ("Dictionaries", "What does d.get('z', 0) return if 'z' is not a key?",
     ["None", "Error", "0", "'z'"], 2, "get returns the default when the key is missing."),
    ("Dictionaries", "Which loop gives both keys and values?",
     ["for k in d", "for k, v in d.items()", "for v in d.values()", "for k in d.keys()"], 1,
     ".items() yields (key, value) pairs."),
    ("Dictionaries", "Can a list be used as a dictionary key?",
     ["Yes", "No", "Only if empty", "Only in Python 2"], 1, "Keys must be immutable (hashable); lists are not."),
    ("Dictionaries", "What is len({'x': 1, 'y': 2, 'x': 3})?",
     ["1", "2", "3", "Error"], 1, "Duplicate keys overwrite each other, leaving 2 keys."),
]
