"""Find your Telegram chat id (run once, after you have pressed Start in your bot's chat).
   python get_chat_id.py
Then put the number in .env as  TELEGRAM_CHAT_ID=...   (the bot token is read from .env; it is never printed)."""
from src import notify

try:
    chats = notify.get_chat_ids()
except notify.NotifyError as e:
    raise SystemExit(f"Could not read Telegram updates: {e}")
if not chats:
    raise SystemExit("No messages found yet. Open Telegram, find your bot, press Start, send it 'hi', "
                     "then run this command again.")
for cid, name in chats.items():
    print(f"chat id: {cid}   (name: {name})")
print("\nPut this line in your .env file, then save:   TELEGRAM_CHAT_ID=<the number above>")
