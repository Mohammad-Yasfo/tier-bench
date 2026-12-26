# tier-bench

Does an agent behave the same on Amazon Bedrock's Flex tier as on Standard?

`PROTOCOL.md` is the plan, written before the main run. The code is part of it.

```
python -m unittest discover -s tests
python -m tierbench.main_run --window 0 --dry
python -m tierbench.main_run --window 0      # calls Bedrock and costs money
python -m tierbench.analyze                  # only after the last window
```

Needs Python 3.10 or newer, `boto3` and `numpy`. All people, companies and
figures in the simulated office are invented.
