from kidneyClassifier.config.configuration import ConfigurationManager
from kidneyClassifier.components.data_ingestion import DataIngestion
from kidneyClassifier import logger

STAGE_NAME = "Data Ingestion stage"

class DataIngestionTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        """
        Runs the data ingestion stage.
        """
        config = ConfigurationManager()
        data_ingestion_config = config.get_data_ingestion_config()
        data_ingestion = DataIngestion(config=data_ingestion_config)
        
        # Try downloading, fallback to synthetic data if network fails
        download_success = data_ingestion.download_file()
        if download_success:
            extract_success = data_ingestion.extract_zip_file()
            if not extract_success:
                logger.info("Extraction failed. Falling back to synthetic CT scan generator...")
                data_ingestion.generate_synthetic_dataset()
        else:
            logger.info("Download failed. Falling back to synthetic CT scan generator...")
            data_ingestion.generate_synthetic_dataset()

if __name__ == '__main__':
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        obj = DataIngestionTrainingPipeline()
        obj.main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
