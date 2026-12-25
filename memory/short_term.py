class ShortTermMemory:

    def __init__(self, max_turns=3):
        self.history = []
        self.max_messages = max_turns * 2

    def add_message(self, role, content):

        self.history.append({
            "role": role,
            "content": content
        })

        self.history = self.history[-self.max_messages:]

    def get_history(self):
        return self.history.copy()

    def clear(self):
        self.history.clear()
