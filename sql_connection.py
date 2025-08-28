import mysql.connector

try:
    # Connect to MySQL server
    connection = mysql.connector.connect(
        host='localhost',
        user='root',
        password='Nikhil301297@mysql',
        database='nikhil'
    )

    if connection.is_connected():
        print("Connected to MySQL")

        # Create a cursor object
        cursor = connection.cursor()

        # SQL query to fetch all data from customer1 table
        query = "SELECT * FROM customer1"
        cursor.execute(query)

        # Fetch all rows
        rows = cursor.fetchall()

        # Print column headers
        column_names = [desc[0] for desc in cursor.description]
        print(" | ".join(column_names))

        # Print each row
        for row in rows:
            print(row)

except mysql.connector.Error as e:
    print("Error while connecting to MySQL", e)

finally:
    if connection.is_connected():
        cursor.close()
        connection.close()
        print("MySQL connection closed")


