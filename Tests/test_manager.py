def get_test_ids():
    test_ids_file_path = 'Tests/tests_to_execute.txt'
    with open(test_ids_file_path, 'r') as file:
        test_ids = [line.strip() for line in file]
    return test_ids
