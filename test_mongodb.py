from pymongo import MongoClient

uri = "mongodb+srv://VectorDB:l3O1GZDzPKFm1wAk@cluster0.dypxasx.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
client = MongoClient(uri)

print(client.list_database_names())


db = client["rag_db"]                 # Tạo hoặc chọn database
collection = db["documents"]         # Tạo hoặc chọn collection

# Thêm tài liệu
collection.insert_one({
    "text": "Xin chào, đây là dữ liệu test",
    "source": "demo"
})

# Truy vấn
for doc in collection.find():
    print(doc)