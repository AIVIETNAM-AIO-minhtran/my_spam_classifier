from dataclasses import dataclass
@dataclass
class Email:
    subject: str = ''
    message: str = ''
    is_spam: bool = False

    def get_text(self) -> str:
        return self.subject + ' ' +self.message