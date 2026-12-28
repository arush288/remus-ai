from remus.knowledge import rebuild_index

if __name__ == "__main__":
    count = rebuild_index()
    print(f"Indexed {count} knowledge chunks.")
    print("Place permitted .txt or .md files in data/knowledge, then run this command again.")
