"""錯誤碼固定一小組；前端依 code 決定怎麼顯示，message 給人看。"""


class OpError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message
