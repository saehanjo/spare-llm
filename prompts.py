prompt_template_2labels = """Classify the following text as either {label0} or {label1} based on its content. You must respond with one of the given labels.

TEXT: {text}

ANSWER: """

prompt_template_4labels = """Classify the following text as either {label0}, {label1}, {label2}, or {label3} based on its content. You must respond with one of the given labels.

TEXT: {text}

ANSWER: """

prompt_multichoice_template = """A highly knowledgeable and intelligent AI answers multiple-choice questions about {subject}.

{question}

A) {A}
B) {B}
C) {C}
D) {D}

ANSWER: """

prompt_hellaswag_template = """Choose the most plausible continuation for the story. Please answer with the letter of the correct answer.

{ctx}

A) {A}
B) {B}
C) {C}
D) {D}

ANSWER: """